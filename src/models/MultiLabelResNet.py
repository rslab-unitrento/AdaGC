import logging
import os
import typing
import warnings

warnings.filterwarnings("ignore")

import lightning.pytorch as pl
import numpy as np
import timm
import torch
import torchmetrics
from torch import nn, optim
from torchmetrics import classification as cls_metrics

import spml_sota
from models.utils import (ConditionalCosineScheduler,
                          ConditionalExponentialScheduler, ResModel,
                          create_ema_model, update_ema_variables)
from spml_sota.mixup import mixup_data_xy

MODEL_LIST = {"resnet18", "resnet34", "resnet50", "resnet101", "resnet152", "densenet121", "densenet169", "densenet201"}
FEAT_DIM = {
    "resnet18": 512,
    "resnet34": 512,
    "resnet50": 2048,
    "resnet101": 2048,
    "resnet152": 2048,
    "densenet121": 1024,
    "densenet169": 1664,
    "densenet201": 1920,
}
THRESHOLD = 0.5

PRIOR = {
    "BEN": [  #  true prior vector.  Prior of each binary label.
        0.14136233,
        0.02689693,
        0.37094055,
        0.06385814,
        0.18063572,
        0.21454485,
        0.25277146,
        0.06340411,
        0.26974284,
        0.32094706,
        0.33123415,
        0.02936045,
        0.02660685,
        0.26988577,
        0.00310252,
        0.04768971,
        0.00281665,
        0.12807782,
        0.15098099,
    ],
    "AID": [
        0.03279599,
        0.49082823,
        0.72984991,
        0.67315175,
        0.03224013,
        0.11506392,
        0.09060589,
        0.07170650,
        0.75931072,
        0.78265703,
        0.08504724,
        0.07392996,
        0.09783212,
        0.03613118,
        0.80100055,
        0.28293496,
    ],
}
EXPECTED_POS_LABELS = {
    "BEN": 2.9,
    "AID": 5.2,
}

CLIP_PATHS = {
    "RemoteCLIP": 'checkpoints/RemoteCLIP-ViT-B-32.pt',
    "GeoRSCLIP": 'checkpoints/RS5M_ViT-B-32.pt',
}

class MultiLabelResNet(pl.LightningModule):
    def __init__(
        self,
        dataset_name: str,
        n_classes: int,
        model_name: str,
        n_channels: int,
        img_size: int,
        n_tr_bs: int,
        optimizer_name: str,
        lr: float,
        schdt: str,
        schdv: list,
        epochs: int,
        loss_type: typing.Literal[
            "AN",
            "IUN",
            "AN-LS",
            "WAN",
            "EPR",
            "ROLE",
            "nnPU",
            "LL-R",
            "LL-Ct",
            "LL-Cp",
            "LAC",
            "GR",
            "Dist-PU",
            "ELR",
            "MIME",
            "MIME-AELR",
            "AELR",
            "AELR-wHard",
            "AELR-2view",
            "MIME-AELR",
            "AELR-2nets",
            "RCML",
        ] = "AN",
        method: typing.Literal[
            "none",
            "BoostLU",
            "LAC",
            "Dist-PU",
            "MIME",
            "proposed",
            "RCML",
            "LCR",
        ] = "none",
        use_norm_in_header: bool = False,
        temperature: float = 1.0,
        ema_alpha: float = 0.999,
        use_gt_labels: bool = False,  #
        observed_label_matrix: np.ndarray | None = None,
        use_teacher_model: bool = True,
        # AN-LS hyperparameter
        label_smoothing: float = 0.0,
        # WAN hyperparameter
        gamma: float = 0.05,
        # EPR/ROLE hyperparameter
        # expected_num_pos: float = EXPECTED_POS_LABELS,
        # nnPU hyperparameters
        beta: float = 0.0,
        # nnPU/Dist-PU hyperparameters
        # prior: list[float] = PRIOR,
        # LL-(R/Ct/Cp) hyperparameter
        delta_rel: float = 0.2,
        # LL-(R/Ct/Cp)/ROLE/BoostLU/GR hyperparameter
        lr_mul_factor: float = 1,
        # dist-PU hyperparameters
        dpu_warmup_length: int = 10,  # warmup stage length
        dpu_warmup_mu: float = 0.002,  # mu used in the warmup stage (corresponding to co_mu in the original code)
        dpu_base_entropy: float = 0.004,  # initial entropy weight used after warmup stage (corresponding to co_entropy in the original code)
        dpu_mixup_mu: float = 5.0,  # mu used to weight the mixup loss
        dpu_mixup_entropy: float = 0.04,  # entropy weight used in the mixup loss
        dpu_mixup_alpha: float = 6.0,  # mixup alpha
        # BoostLU hyperparameters
        boostlu_alpha: float = 5,
        # LAC hyperparameters
        lac_temperature: float = 0.5,  # LAC hyperparameter
        lac_epochs_1st_stage: int = 10,
        lac_thresholds: list = [0.6, 0.9],
        lac_queue_size: int = 512,
        lac_loss_weights: list = [
            1.0,
            1.0,
        ],  # corresponding to L_plc, L_lac, respectively (weight of L_an=1.0)
        # GRLoss hyperparameters
        gr_linear_init: int = 10,  # length of the early learning stage
        gr_beta: list = [0, -2, 2, -2],  # [w_0,b_0,w_max,b_max]   10,-8?
        gr_alpha: list = [0.5, 2.0, 0.8, 0.5],  # [mu_0,sigma_0,mu_max,sigma_max]
        gr_q: list = [0.01, 1.0],  # [q2,q3]
        # ELR hyperparameters
        elr_lambda: float = 0.5,
        elr_adaptive_lambda: bool = False,
        elr_adaptive_sigmoidc: float = 5.0,
        elr_lambda_min: float = 1.0,
        elr_adaptive_beta: bool = False,
        elr_beta_max: float = 1.0,
        elr_beta: float = 0.3,
        elr_gamma: float = 0.5,
        elr_remove_positive: bool = True,
        elr_num_samples: int = -1,
        elr_mixup_alpha: float = 0,
        elr_use_student_ema_labels: bool = True,
        elrh_negative_threshold: float = 0.3,
        # RCML
        rcml_start: int = 60,
        rcml_end: int = 60,
        rcml_miss_alpha: float = 0.2,
        rcml_lambda2: float = 1,
        rcml_lambda3: float = 0.1,
        rcml_sigma: float = 10000,
        # LCR
        lcr_clip_type: str = 'RemoteCLIP',
        lcr_alpha: float = 1.0,
        lcr_similarity_type: str = 'euclidean',  # 'euclidean' or 'dot'
        lcr_similarity_normalize: bool = True,
        # AELR hyperparameters
        aelr_trigger_epoch: int = 0,
        proposed_check_buffer: int = 0,  # for adaptive detection
        proposed_smooth_buffer: int = 0,  # for smoothening the mAP values
        mime_beta: float = 0.001,
        mime_epochs_warmup: int = 30,
        mime_tau: float = 0.3,
        mime_latent_prior: bool = False,
        save_path: str | None = None,  # for saving accuracies
        # for saving test predictions
        test_path: str | None = None,
        **kwargs,
    ):
        super().__init__()
        self.clilogger = logging.getLogger("models.MultiLabelResNet")
        assert loss_type in [
            "AN",
            "IUN",
            "AN-LS",
            "WAN",
            "EPR",
            "ROLE",
            "nnPU",
            "LL-R",
            "LL-Ct",
            "LL-Cp",
            "LAC",
            "GR",
            "Dist-PU",
            "ELR",
            "MIME",
            "MIME-AELR",
            "AELR",
            "AELR-wHard",
            "AELR-2view",
            "MIME-AELR",
            "RCML",
        ], "Invalid loss type"
        if use_gt_labels and loss_type != "AN":
            loss_type = "AN"
            self.clilogger.warning("Only AN loss is supported for use_gt_labels=True. Switching loss type to AN.")

        assert method in [
            "none",
            "BoostLU",
            "LAC",
            "Dist-PU",
            "proposed",
            "MIME",
            "RCML",
            "LCR",
        ], "Invalid method"
        if use_gt_labels and method != "none":
            method = "none"
            self.clilogger.warning("Only none method is supported for use_gt_labels=True. Switching method to none.")

        self.use_gt_labels = use_gt_labels
        self.loss_type = loss_type
        self.method = method
        self.n_classes = n_classes
        self.img_size = img_size
        self.n_tr_bs = n_tr_bs

        hyperparameters = ["lr"]

        # Create model
        if model_name not in MODEL_LIST:
            self.clilogger.error(f"Model name must be one of {MODEL_LIST}, got {model_name}")
            raise ValueError(f"Model name must be one of {MODEL_LIST}, got {model_name}")
        self.model = timm.create_model(
            model_name, in_chans=n_channels, num_classes=self.n_classes, pretrained=(n_channels == 3)
        )
        assert isinstance(self.model, nn.Module)

        if n_channels == 3:
            prior = PRIOR["AID"]
            expected_num_pos = EXPECTED_POS_LABELS["AID"]
        else:
            prior = PRIOR["BEN"]
            expected_num_pos = EXPECTED_POS_LABELS["BEN"]
        # Create loss module
        match self.loss_type:
            case "AN":
                self.loss_module = spml_sota.role.ANLoss()  # it's BCE
            case "IUN":
                self.loss_module = spml_sota.role.IUNLoss()
            case "AN-LS":
                self.loss_module = spml_sota.role.ANLSLoss(label_smoothing=[label_smoothing])
                hyperparameters.append("label_smoothing")
            case "WAN":
                self.loss_module = spml_sota.role.WANLoss(gamma=gamma)
                hyperparameters.append("gamma")
            case "EPR":
                self.loss_module = spml_sota.role.EPRLoss(
                    expected_num_pos=expected_num_pos,  # Average number of labels on TRAIN
                )
                # hyperparameters.append("expected_num_pos")
            case "ROLE":
                assert observed_label_matrix is not None
                self.loss_module = spml_sota.role.ROLELoss(
                    observed_label_matrix,
                    expected_num_pos=expected_num_pos,  # Average number of labels on TRAIN
                )
                # hyperparameters.extend(["lr_mul_factor", "expected_num_pos"])
                hyperparameters.extend(["lr_mul_factor"])
            case "nnPU":
                self.loss_module = spml_sota.nn_pu.NNPURisk(prior=prior, beta=beta)
                # hyperparameters.extend(["beta", "prior"])
                hyperparameters.extend(["beta"])
            case "LL-R" | "LL-Ct" | "LL-Cp":
                assert observed_label_matrix is not None
                self.loss_module = spml_sota.ll.LLLoss(
                    mod_scheme=self.loss_type,
                    delta_rel=delta_rel,
                    observed_label_matrix=observed_label_matrix,
                )
                hyperparameters.extend(["delta_rel", "lr_mul_factor"])
            case "GR":
                self.loss_module = spml_sota.grl.GRLoss(
                    gr_linear_init=gr_linear_init,
                    gr_beta=gr_beta,
                    gr_alpha=gr_alpha,
                    gr_q=gr_q,
                )
                hyperparameters.extend(["gr_linear_init", "gr_beta", "gr_alpha", "gr_q"])
            case "Dist-PU":
                self.loss_module = spml_sota.dist_pu.DistPULoss(
                    priors=prior,
                    warmup_mu=dpu_warmup_mu,
                    base_co_entropy=dpu_base_entropy,
                    mixup_mu=dpu_mixup_mu,
                    mixup_entropy=dpu_mixup_entropy,
                )
                self.dpu_warmup_length = dpu_warmup_length
                self.mixup_alpha = dpu_mixup_alpha
                hyperparameters.extend(
                    [
                        "dpu_warmup_length",
                        "dpu_warmup_mu",
                        "dpu_base_entropy",
                        "dpu_mixup_mu",
                        "dpu_mixup_entropy",
                        "dpu_mixup_alpha",
                    ]
                )
            case "ELR":
                self.loss_module = spml_sota.elr.ELR_loss(
                    num_examp=elr_num_samples,
                    num_classes=self.n_classes,
                    elr_beta=elr_beta,
                    elr_lambda=elr_lambda,
                )
                hyperparameters.append("elr_beta")
                hyperparameters.append("elr_lambda")
                # self.elr_mixup_alpha = elr_mixup_alpha
                # hyperparameters.append("elr_mixup_alpha")
            case "MIME":
                self.loss_module = spml_sota.mime.MIMELoss(mime_beta=mime_beta)
                hyperparameters.extend(["mime_epochs_warmup", "mime_beta", "mime_tau", "mime_latent_prior"])
            case "AELR" | "AELR-2view":
                assert use_teacher_model, "AELR requires teacher model!"
                self.loss_module = spml_sota.elr.Adaptive_ELR_loss(
                    num_examp=elr_num_samples,
                    num_classes=self.n_classes,
                    elr_beta=elr_beta,
                    elr_lambda=elr_lambda,
                    elr_gamma=elr_gamma,
                    elr_remove_positive=elr_remove_positive,
                    elr_adaptive_lambda=elr_adaptive_lambda,
                    elr_adaptive_sigmoidc=elr_adaptive_sigmoidc,
                    elr_lambda_min=elr_lambda_min,
                    elr_adaptive_beta=elr_adaptive_beta,
                    elr_beta_max=elr_beta_max,
                    elr_use_student_ema_labels=elr_use_student_ema_labels,
                )
                hyperparameters.extend(["elr_beta", "elr_lambda", "aelr_trigger_epoch", "elr_mixup_alpha", "elr_gamma"])
                self.aelr_trigger_epoch = aelr_trigger_epoch
                self.elr_mixup_alpha = elr_mixup_alpha
            case "AELR-wHard":
                assert use_teacher_model, "AELR requires teacher model!"
                self.loss_module = spml_sota.elr.Adaptive_ELR_loss_w_hard_correct(
                    num_examp=elr_num_samples,
                    num_classes=self.n_classes,
                    elr_beta=elr_beta,
                    elr_lambda=elr_lambda,
                    elr_gamma=elr_gamma,
                    negative_threshold=elrh_negative_threshold,
                )
                hyperparameters.append("elr_beta")
                hyperparameters.append("elr_lambda")
                hyperparameters.append("elrh_negative_threshold")
                self.elr_mixup_alpha = elr_mixup_alpha
                hyperparameters.append("elr_mixup_alpha")
                self.aelr_trigger_epoch = aelr_trigger_epoch
                hyperparameters.append("aelr_trigger_epoch")
            case "MIME-AELR":
                assert use_teacher_model, "AELR requires teacher model!"
                self.loss_module = spml_sota.mime.MIME_AELR_Loss(
                    mime_beta=mime_beta,
                    num_examp=elr_num_samples,
                    num_classes=self.n_classes,
                    elr_beta=elr_beta,
                    elr_lambda=elr_lambda,
                    elr_gamma=elr_gamma,
                    elr_remove_positive=elr_remove_positive,
                )
                self.aelr_trigger_epoch = aelr_trigger_epoch
                hyperparameters.append("aelr_trigger_epoch")
                self.elr_mixup_alpha = elr_mixup_alpha
                hyperparameters.append("elr_mixup_alpha")
            case "LAC":
                self.loss_module = spml_sota.lac.LACFullLoss(
                    feat_dim=FEAT_DIM[model_name],
                    temperature=lac_temperature,
                    lac_thresholds=lac_thresholds,
                    lac_queue_size=lac_queue_size,
                    lac_loss_weights=lac_loss_weights,
                )
                self.lac_epochs_1st_stage = lac_epochs_1st_stage
                hyperparameters.extend(
                    [
                        "lac_temperature",
                        "lac_thresholds",
                        "lac_queue_size",
                        "lac_loss_weights",
                    ]
                )
            case "RCML":
                self.swapRateCalculator = spml_sota.rcml.SwapRateCalculator(
                    start=rcml_start,
                    end=rcml_end,
                    epochs=epochs,
                )
                self.loss_module = spml_sota.rcml.RCMLLoss(
                    miss_alpha=rcml_miss_alpha,
                    extra_beta=1-rcml_miss_alpha,
                    lambda2=rcml_lambda2,
                    lambda3=rcml_lambda3,
                    sigma=rcml_sigma,
                )
            case _:
                self.clilogger.error(f"{self.loss_type} is not implemented yet")
                raise NotImplementedError(f"{self.loss_type} is not implemented yet")
        # trigger corresponding method
        match self.method:
            case "none":
                self.model = ResModel(
                    self.model,
                    use_norm_in_header=use_norm_in_header,
                    temperature=temperature,
                )
            case "BoostLU":
                self.model = spml_sota.boostlu.BoostLUModel(
                    self.model,
                    feat_dim=FEAT_DIM[model_name],
                    num_classes=self.n_classes,
                    alpha=boostlu_alpha,
                )
                hyperparameters.append("boostlu_alpha")
            case "LAC":
                self.model = spml_sota.lac.build_LEModel(
                    self.model,
                    feat_dim=FEAT_DIM[model_name],
                    num_class=self.n_classes,
                    img_size=img_size,
                )
            case "MIME":
                assert observed_label_matrix is not None
                self.model = spml_sota.mime.build_MIMEModel(
                    self.model,
                    feat_dim=FEAT_DIM[model_name],
                    num_class=self.n_classes,
                    img_size=img_size,
                    trainable_latent_prior=mime_latent_prior,
                )
                self.mime_tau = mime_tau
                self.mime_epochs_warmup = mime_epochs_warmup
                # for updating pseudo labels
                self.pseudo_labels: torch.Tensor
                self.register_buffer("pseudo_labels", torch.Tensor(observed_label_matrix))
                self.single_labels: torch.Tensor
                self.register_buffer("single_labels", torch.Tensor(observed_label_matrix.copy()))
            case "Dist-PU":
                assert observed_label_matrix is not None
                self.pseudo_labels: torch.Tensor
                self.register_buffer(
                    "pseudo_labels",
                    torch.as_tensor(
                        observed_label_matrix,
                        dtype=torch.float,
                    ),
                )
                self.epoch_pseudo_labels: torch.Tensor
                self.register_buffer(
                    "epoch_pseudo_labels",
                    torch.zeros(
                        observed_label_matrix.shape,
                        dtype=torch.float,
                    ),
                )
            case "proposed":
                # self.model = ResModel(
                #     self.model,
                #     use_norm_in_header=use_norm_in_header,
                #     temperature=temperature,
                # )
                # setting variables for adaptive detection according to val_ns_mAP
                assert use_teacher_model, "AELR requires teacher model!"
                self.val_maps = []
                self.check_buffer = proposed_check_buffer
                self.smooth_buffer = proposed_smooth_buffer if proposed_smooth_buffer >= 0 else 0
                if self.smooth_buffer > 0: self.val_maps_smth = []
                self.aelr_trigger_epoch = epochs
                self.save_path = save_path
            case "RCML":
                self.model = spml_sota.rcml.MultiOutputResNet(self.model)
                self.model2 = timm.create_model(
                    model_name, in_chans=n_channels, num_classes=self.n_classes, pretrained=False
                )
                self.model2 = spml_sota.rcml.MultiOutputResNet(self.model2)
            case "LCR":
                self.dataset_name = dataset_name
                self.lcr_alpha = lcr_alpha
                self.text_encoder = spml_sota.lcr.get_text_encoder(CLIP_PATHS[lcr_clip_type])
                self.text_tokenizer = spml_sota.lcr.SimpleTokenizer()
                self.lcr_similarity_type = lcr_similarity_type
                self.lcr_similarity_normalize = lcr_similarity_normalize
            case _:
                self.clilogger.error(f"{self.method} is not valid")
                raise ValueError(f"{self.method} is not valid")
        # for monitoring training EMA prediction quality
        if self.loss_type == 'AN' and self.method == 'none':
            self.stu_ema_p: torch.Tensor
            self.register_buffer("stu_ema_p", torch.zeros(elr_num_samples, self.n_classes, dtype=torch.float))

        # teacher model
        if use_teacher_model:
            self.tea_model = create_ema_model(self.model)
            self.ema_alpha = ema_alpha
        # optimizer
        self.optimizer_name = optimizer_name
        # learning rate
        self.lr = lr
        self.lr_mul_factor = lr_mul_factor
        self.max_epochs = epochs
        # scheduler
        self.schdt = schdt  # scheduler type
        self.schdv = schdv  # scheduler values

        # for recording accuracies
        self.model_keys: list[typing.Literal["T", "S"]] = ["S", "T"] if use_teacher_model else ["S"]

        # AP metric
        ap = cls_metrics.MultilabelAveragePrecision(num_labels=n_classes, average="none", thresholds=None)

        # others
        metrics_coll = torchmetrics.MetricCollection(
            dict(
                mAP=cls_metrics.MultilabelAveragePrecision(
                    num_labels=n_classes,
                    thresholds=None,
                ),
                oa=cls_metrics.MultilabelAccuracy(
                    num_labels=n_classes,
                    threshold=THRESHOLD,
                ),
                mf1=cls_metrics.MultilabelF1Score(
                    num_labels=n_classes,
                    threshold=THRESHOLD,
                ),
                mprecision=cls_metrics.MultilabelPrecision(
                    num_labels=n_classes,
                    threshold=THRESHOLD,
                ),
                mrecall=cls_metrics.MultilabelRecall(
                    num_labels=n_classes,
                    threshold=THRESHOLD,
                ),
                coverage=cls_metrics.MultilabelCoverageError(
                    num_labels=n_classes,
                ),
                rankloss=cls_metrics.MultilabelRankingLoss(
                    num_labels=n_classes,
                ),
                hamming=cls_metrics.HammingDistance(
                    task="multilabel",
                    num_labels=n_classes,
                ),
            ),
        )
        metrics = dict()
        aps = dict()
        for mk in self.model_keys:
            for step_key in "train", "val", "test":
                for lk in "gt", "ns":
                    metrics[f"{mk}{step_key}_{lk}"] = metrics_coll.clone(prefix=f"{mk}{step_key}_{lk}_")
                    aps[f"{mk}{step_key}_{lk}"] = ap.clone()
        if self.method == "RCML":
            for lk in "gt", "ns":
                metrics[f"Sval_{lk}_2"] = metrics_coll.clone(prefix=f"Sval_{lk}_2_")
        if self.loss_type=='AELR':
            self.pseudo_acc = metrics_coll.clone(prefix="pseudo_")
        # for monitoring training EMA prediction quality
        if self.loss_type == 'AN' and self.method == 'none':
            self.stu_ema_p_acc = metrics_coll.clone(prefix="stu_ema_")
        self.metrics = nn.ModuleDict(metrics)
        self.aps = nn.ModuleDict(aps)

        self.save_hyperparameters(*hyperparameters)
        self.test_path = test_path
    
    def on_fit_start(self):
        # Shift current_epoch only when resuming from checkpoint, otherwise the resumed epoch will be counted as the first epoch and get retrained
        if self.trainer.ckpt_path is not None and self.trainer.fit_loop.epoch_progress.current.completed > 0:
            self.trainer.fit_loop.epoch_progress.current.completed += 1
    
    def load_state_dict(self, state_dict, strict=True):
        # overwritten self.loss_module.labels weights
        if hasattr(self.loss_module, 'labels'):
            k = 'loss_module.labels'
            loss_lbls = state_dict.get(k, torch.zeros(1))
            if loss_lbls != self.loss_module.labels.shape:
                state_dict[k] = torch.zeros(self.loss_module.labels.shape)
        super().load_state_dict(state_dict, strict=strict)

    def forward(self, imgs):
        # Forward function that is run when visualizing the graph
        logits = self.model(imgs)
        if isinstance(logits, tuple):
            logits = logits[0]
        logits = torch.clamp(logits, min=-32, max=32)  # clip logits to improve numerical stability
        return logits

    def configure_optimizers(self):
        if self.loss_type == "ROLE":
            params = [
                {
                    "params": [param for param in list(self.model.parameters())],
                    "lr": self.lr,
                },
                {
                    "params": [param for param in list(self.loss_module.parameters())],
                    "lr": self.lr * self.lr_mul_factor,
                },
            ]
        elif self.method == "RCML":
            params = [
                {
                    "params": [param for param in list(self.model.parameters())]+[param for param in list(self.model2.parameters())],
                    "lr": self.lr,
                },
            ]
        elif self.method != "LAC" and self.lr_mul_factor != 1:
            params = [
                {
                    "params": [param for param in list(self.model.feature_extractor.parameters())],
                    "lr": self.lr,
                },
                {
                    "params": [param for param in list(self.model.header.parameters())],
                    "lr": self.lr * self.lr_mul_factor,
                },
            ]
        else:
            params = self.parameters()
        # We will support Adam or SGD as optimizers.
        if self.optimizer_name == "adam":
            # AdamW is Adam with a correct implementation of weight decay (see here
            # for details: https://arxiv.org/pdf/1711.05101.pdf)
            optimizer = optim.AdamW(params, lr=self.lr, weight_decay=1e-8)  # type: ignore # 0.1?
        elif self.optimizer_name == "sgd":
            optimizer = optim.SGD(params, lr=self.lr, momentum=0.9, weight_decay=1e-4)  # type: ignore
        else:
            self.clilogger.error(f'Unknown optimizer: "{self.optimizer_name}"')
            raise ValueError(f'Unknown optimizer: "{self.optimizer_name}"')

        # scheduler
        if self.schdt == "none":
            return optimizer
        else:
            scheduler = self._get_scheduler(optimizer)
            return {"optimizer": optimizer, "lr_scheduler": scheduler}

    def training_step(
        self,
        batch: dict[str, torch.Tensor | tuple[torch.Tensor, torch.Tensor]],
        batch_idx: int,
    ) -> dict[str, torch.Tensor]:
        # "batch" is the output of the training data loader. It can be a mapping
        # to Tensors usually, or to pairs of Tensors in the case of LAC images
        # (weak / strong augmentations)
        imgs, mlbl, slbl = (
            batch["image"],
            batch["label"].float(),  # type: ignore
            batch["singlelabel"].float(),  # type: ignore
        )  # labels should be float
        if self.loss_type == "AELR-2view":
            imgs1 = batch["image1"]
            logits1 = self.forward(imgs1)
            tea_logits1 = self.tea_model(imgs1)
        if "AELR" in self.loss_type and self.elr_mixup_alpha > 0 and self.current_epoch >= self.aelr_trigger_epoch:
            assert not isinstance(imgs, tuple) and not isinstance(slbl, tuple)
            imgs_mix, slbl_mix, lam, mix_ind = mixup_data_xy(imgs, slbl, alpha=self.elr_mixup_alpha)
            logits = self.forward(imgs_mix)
            target = slbl if self.loss_type == "AELR-wHard" else slbl_mix
            mixup_l = lam
            mixup_ind = mix_ind
            logits_org = self.forward(imgs)
            preds = torch.sigmoid(logits_org).detach()
        elif "AELR" in self.loss_type:
            logits = self.forward(imgs)
            target = slbl
            mixup_l = 1
            mixup_ind = None
            preds = torch.sigmoid(logits).detach()
        match self.method:
            case "Dist-PU":
                logits, third_arg = spml_sota.dist_pu.forward(
                    self.model,
                    batch,  # type: ignore
                    self.epoch_pseudo_labels,
                    self.current_epoch,
                    self.dpu_warmup_length,
                    self.mixup_alpha,
                )
            case "LAC":
                logits, third_arg = spml_sota.lac.forward(
                    self.model,  # type: ignore
                    batch,  # type: ignore
                    is_2nd_stage=self.current_epoch >= self.lac_epochs_1st_stage and self.training,
                )
            case "MIME":
                logits, third_arg = spml_sota.mime.forward(
                    self.model,  # type: ignore
                    batch,  # type: ignore
                    # self.pseudo_labels,
                    # self.current_epoch,
                    # self.mime_epochs_warmup,
                    # self.mime_tau,
                )
            case "proposed":
                pass
            case "RCML":
                logits1, l2_logits_m1 = self.model(imgs)
                logits2, l2_logits_m2 = self.model2(imgs)
                logits1 = torch.clamp(logits1, min=-32, max=32)
                logits2 = torch.clamp(logits2, min=-32, max=32)
                swap_rate = self.swapRateCalculator.calculate_swap_rate(self.current_epoch+1)
                logits = {"logits_1": logits1, "logits_2": logits2, 
                          "l2_logits_m1": l2_logits_m1, "l2_logits_m2": l2_logits_m2} 
                self.log("swap_rate", swap_rate, on_step=True, on_epoch=False, sync_dist=True)
            case "LCR":
                logits = self.forward(imgs)
                probs = torch.sigmoid(logits)
                lcr = spml_sota.lcr.compute_LLCR(probs, self.sim_matrix)
            case _:
                logits = self.forward(imgs)
                target = slbl
                mixup_l = 1
                mixup_ind = None
                preds = torch.sigmoid(logits).detach()
        
        # for monitoring training EMA prediction quality
        if self.loss_type == 'AN' and self.method == 'none':
            ids = batch["id"]
            self.stu_ema_p[ids] = 0.8 * self.stu_ema_p[ids] + 0.2 * preds

        # the third arg is usually ignored except for methods that require the
        # oracle (i.e., IUN, default) or the index for the stored label matrix
        # like in "ROLE", "LL-R", "LL-Ct", and "LL-Cp"
        match self.loss_type:
            case "ROLE" | "LL-R" | "LL-Ct" | "LL-Cp" | "ELR" | "AELR" | "AELR-2view" | "AELR-wHard":
                third_arg = batch["id"]
            case "IUN":
                third_arg = mlbl
            case "Dist-PU" | "MIME" | "LAC":
                pass  # already computed above
            case _:
                third_arg = None

        if isinstance(logits, dict):  # RCML
            logits_list = [logits["logits_1"].detach()]
        elif isinstance(logits, tuple):  # LAC
            logits_list = [logits[0].detach()]
        else:
            logits_list = [logits.detach()]
        # teacher model predictions
        if len(self.model_keys) > 1:
            if isinstance(imgs, list):  # LAC
                imgs = imgs[0]
            tea_logits = self.tea_model(imgs)
            if isinstance(tea_logits, tuple):  # MIME
                tea_logits = tea_logits[0]
            logits_list.append(tea_logits.detach())
            # if "AELR" in self.loss_type and self.elr_mixup_alpha > 0 and self.current_epoch >= self.aelr_trigger_epoch:
            #     tea_logits = self.tea_model(imgs_mix)

        # calculate loss
        pseudo_lbls = None
        if self.use_gt_labels:
            loss = self.loss_module(logits, mlbl, third_arg)
        else:
            if self.loss_type == "ELR":
                # loss, bce_loss, elr_reg, elr_reg_pos, n_keep = \
                loss, bce_loss, elr_reg = self.loss_module(logits, slbl, third_arg)
            elif self.loss_type == "AELR":
                trigger = self.current_epoch >= self.aelr_trigger_epoch
                loss, bce_loss, elr_reg, pseudo_lbls = self.loss_module(
                    logits,
                    tea_logits,
                    third_arg,
                    target,
                    preds,
                    trigger,
                    mixup_l,
                    mixup_ind,
                    [self.aelr_trigger_epoch, self.current_epoch, self.max_epochs],
                )
            elif self.loss_type == "AELR-wHard":
                trigger = self.current_epoch >= self.aelr_trigger_epoch
                loss, bce_loss, elr_reg = self.loss_module(
                    logits, tea_logits, third_arg, target, preds, trigger, mixup_l, mixup_ind
                )
            elif self.loss_type == "AELR-2view":
                trigger = self.current_epoch >= self.aelr_trigger_epoch
                loss_, bce_loss_, elr_reg_ = self.loss_module(
                    logits, tea_logits, third_arg, target, trigger, mixup_l, mixup_ind
                )
                loss1, bce_loss1, elr_reg1 = self.loss_module(logits1, tea_logits1, third_arg, target, trigger, 1)
                loss = loss_ + loss1
                bce_loss = bce_loss_ + bce_loss1
                elr_reg = elr_reg_ + elr_reg1
            elif self.loss_type == "MIME":
                loss = self.loss_module(logits, self.pseudo_labels[batch["id"]], third_arg)
            elif self.loss_type == "RCML":
                loss1, loss2, L2, L3 = self.loss_module(slbl, swap_rate, logits)
                loss = loss1 + loss2 + L3 - L2 
            else:
                loss = self.loss_module(logits, slbl, third_arg)
        
        if self.method == "LCR":
            loss += self.lcr_alpha*lcr

        if "ELR" in self.loss_type:
            return_dict = dict(
                loss=loss,
                bce_loss=bce_loss,
                elr_reg=elr_reg,
                **{k: v for k, v in zip(self.model_keys, logits_list)},
            )
            if self.loss_type=="AELR":
                return_dict['pseudo_lbls'] = pseudo_lbls
            return return_dict
        else:
            return dict(
                loss=loss,
                **{k: v for k, v in zip(self.model_keys, logits_list)},
            )

    def on_train_batch_end(self, outputs: dict[str, torch.Tensor], batch, batch_idx):
        # update state of metric for end of epoch calculations
        for mk in self.model_keys:
            for lk, target in zip(["gt", "ns"], [batch["label"], batch["singlelabel"]]):
                self.metrics[f"{mk}train_{lk}"].update(outputs[mk], target)
                if self.method == "proposed":
                    self.aps[f"{mk}train_{lk}"].update(outputs[mk], target)
        
        # pseudo label accuracy
        if self.loss_type=='AELR' and outputs['pseudo_lbls'] is not None:
            self.pseudo_acc.update(outputs['pseudo_lbls'], batch["label"])
        
        # for monitoring training EMA prediction quality
        if self.loss_type == 'AN' and self.method == 'none':
            self.stu_ema_p_acc.update(self.stu_ema_p[batch['id']], batch["label"])

        # log loss
        self.log("train_loss", outputs["loss"].item(), on_step=True, on_epoch=False, sync_dist=True)
        if "ELR" in self.loss_type:
            self.log("train_bce_loss", outputs["bce_loss"].item(), on_step=True, on_epoch=False, sync_dist=True)
            self.log("train_elr_reg", outputs["elr_reg"].item(), on_step=True, on_epoch=False, sync_dist=True)
        # if "MIME" in self.loss_type:
        #     self.log("train_mime_reg", outputs["mime_reg"], on_step=True, on_epoch=False, sync_dist=True)
        # log lr
        current_lr = self.optimizers().param_groups[0]["lr"]  # type: ignore
        self.log("lr", current_lr, on_step=True, on_epoch=False, sync_dist=True)

    def on_train_epoch_start(self):
        if isinstance(self.loss_module, spml_sota.grl.GRLoss):
            self.loss_module.on_train_epoch_start(
                self.current_epoch,
                self.max_epochs,
            )
        elif isinstance(self.loss_module, spml_sota.dist_pu.DistPULoss):
            assert self.trainer.train_dataloader is not None
            spml_sota.dist_pu.on_train_epoch_start(
                self.trainer.train_dataloader,
                self.loss_module,
                self.current_epoch,
                self.max_epochs,
                self.dpu_warmup_length,
                self.epoch_pseudo_labels,
                self.pseudo_labels,
                self.model,
            )
        elif isinstance(self.loss_module, spml_sota.ll.LLLoss):
            self.loss_module.on_train_epoch_start()
        elif (
            isinstance(self.loss_module, spml_sota.lac.LACFullLoss) and self.current_epoch == self.lac_epochs_1st_stage
        ):
            self.clilogger.info(f"Start the 2nd stage of LAC at epoch {self.current_epoch}.")
        elif isinstance(self.loss_module, spml_sota.mime.MIMELoss) and self.current_epoch == self.mime_epochs_warmup:
            self.clilogger.info(f"Start Generating MIME pseudolabels at epoch {self.current_epoch}.")
        # # # detect early learning
        if self.method == "proposed" and self.current_epoch < self.aelr_trigger_epoch:
            # smoothen the mAP values
            if self.smooth_buffer>0:
                if len(self.val_maps) >= self.smooth_buffer:
                    self.val_maps_smth.append(torch.stack(self.val_maps[-self.smooth_buffer:]).mean())
                val_maps = self.val_maps_smth 
            else:
                val_maps = self.val_maps 
            # check the buffer
            if len(val_maps) >= self.check_buffer:
                if val_maps[-self.check_buffer] == max(val_maps):
                    # # resume model
                    self.aelr_trigger_epoch = self.current_epoch
                    resume_epoch = self.current_epoch - self.check_buffer - int(self.smooth_buffer//2)
                    chk_path = self.save_path
                    all_files = os.listdir(chk_path)
                    for file in all_files:
                        if f"epoch={resume_epoch}-" in file:
                            chk_fpath = os.path.join(chk_path, file)  # type: ignore
                            break
                    # resume models
                    stat_dict = torch.load(chk_fpath, map_location=self.device)["state_dict"]
                    model_states = stat_dict.copy()
                    tea_model_states = stat_dict.copy()
                    for k in stat_dict.keys():
                        if k.startswith("model."):
                            model_states[k[len("model.") :]] = stat_dict[k]
                        if k.startswith("tea_model."):
                            tea_model_states[k[len("tea_model.") :]] = stat_dict[k]
                        model_states.pop(k)
                        tea_model_states.pop(k)
                    self.model.load_state_dict(model_states)
                    self.tea_model.load_state_dict(tea_model_states)
                    self.loss_module.labels = stat_dict["loss_module.labels"]
                    self.clilogger.info(
                        f"Triggering AELR at epoch {self.current_epoch} but "
                        f"resume from {resume_epoch} "
                        f"(best:{val_maps[-self.check_buffer]}/{self.val_maps[resume_epoch+1]}, "
                        f"current:{val_maps[-1]})."
                    )
                    print("resume from:", chk_fpath)
                    # trigger scheduler
                    if self.schdt == "exp" or self.schdt == "cos":
                        self.lr_schedulers().trigger_condition()  # type: ignore
        # LCR
        if self.method == "LCR" and self.current_epoch == 0:
            with torch.no_grad():
                self.sim_matrix = spml_sota.lcr.get_text_similarity(
                    self.text_encoder,
                    self.text_tokenizer,
                    self.device,
                    self.dataset_name,
                    similarity_type=self.lcr_similarity_type,
                    normalize=self.lcr_similarity_normalize,
                )
            print("LCR similarity matrix computed and stored.")

    def on_train_epoch_end(self):
        if isinstance(self.loss_module, spml_sota.ll.LLLoss):
            self.loss_module.on_train_epoch_end()
        elif isinstance(self.loss_module, spml_sota.dist_pu.DistPULoss):
            spml_sota.dist_pu.on_train_epoch_end(
                self.current_epoch,
                self.dpu_warmup_length,
                self.epoch_pseudo_labels,
                self.pseudo_labels,
            )
        elif isinstance(self.loss_module, spml_sota.mime.MIMELoss):
            assert self.trainer.train_dataloader is not None
            spml_sota.mime.on_train_epoch_end(
                self.trainer.train_dataloader,
                self.current_epoch,
                self.mime_epochs_warmup,
                self.model,  # type: ignore
                self.mime_tau,
                self.pseudo_labels,
            )
        self._calculate_accuracy_on_epoch_end("train")

    # for updating the teacher model with EMA
    def optimizer_step(self, *args, **kwargs):
        super().optimizer_step(*args, **kwargs)
        if len(self.model_keys) > 1:
            update_ema_variables(self.model, self.tea_model, self.ema_alpha)

    # # Validation steps
    def validation_step(self, batch, batch_idx):
        self._gether_predictions_on_step_end(batch, "val")
        if self.method == "RCML":
            self._gether_predictions_on_step_end_model2(batch)

    def on_validation_epoch_end(self):
        # avoid calculating metrics during sanity check
        if self.trainer.sanity_checking:
            return
        if self.method == "proposed" and self.current_epoch <= self.aelr_trigger_epoch:
            map = self._calculate_accuracy_on_epoch_end("val", record_model="T")
            self.val_maps.append(map)
        else:
            self._calculate_accuracy_on_epoch_end("val")

    # # Test steps
    def test_step(self, batch, batch_idx):
        self._gether_predictions_on_step_end(batch, "test")

    def on_test_epoch_end(self):
        self._calculate_accuracy_on_epoch_end("test")

    # auxiliary functions
    def _get_scheduler(self, optimizer):
        if self.method == "LAC":
            return spml_sota.lac.get_lac_scheduler(
                optimizer,
                self.schdv,
                self.schdt,
                self.lr,
                self.lac_epochs_1st_stage,
                self.max_epochs,
                self.n_tr_bs,
            )
        assert len(self.schdv) > 0, "Please provide correct scheduler values!"
        if self.schdt == "step":
            self.clilogger.info(f"Initial LR (={self.lr}) is scheduled to reduce at the {self.schdv} epochs.")
            scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, self.schdv, gamma=0.5)
        elif self.schdt == "cos":
            T = int(self.schdv[0])
            self.clilogger.info(f"T:{T}")
            if len(self.schdv) >= 2:
                final_lr = self.schdv[1]
                if len(self.schdv) > 2:
                    self.clilogger.info(
                        f"More values than two ({self.schdv}) are provided for cosine annealing scheduler, only the first two ({T, final_lr}) are used!"
                    )
            else:
                final_lr = 0.00001
            self.clilogger.info(f"Initial LR (={self.lr}) is scheduled to reduce to {final_lr} in {T} epochs.")
            # adaptive version
            if self.method == "proposed":
                T = min(T, self.max_epochs)
                scheduler = ConditionalCosineScheduler(optimizer, final_lr, final_epoch=T)
            else:
                if T < self.max_epochs:
                    lambda_func = lambda epoch: (
                        (final_lr + (1 + np.cos(np.pi * (epoch / T))) * (self.lr - final_lr) / 2) / self.lr
                        if epoch < T
                        else final_lr / self.lr
                    )
                    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda_func)
                else:
                    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T, eta_min=final_lr)  # type: ignore
        elif self.schdt == "exp":
            gamma = self.schdv[0]
            if len(self.schdv) > 1:
                self.clilogger.info(
                    f"More values than one ({self.schdv}) are provided for exponential scheduler, only the first one ({gamma}) is used!"
                )
            if self.method == "proposed":
                scheduler = ConditionalExponentialScheduler(optimizer, gamma)
            else:
                scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma)
        return scheduler

    def _gether_predictions_on_step_end(self, batch, step_key: typing.Literal["val", "test"]):
        # assert step_key in ['val', 'test'], 'Please provide correct step key!'
        imgs, mlbl, slbl = batch["image"], batch["label"], batch["singlelabel"]

        logits = self.model(imgs)
        if isinstance(logits, tuple):  # MIME
            logits = logits[0]
        # teacher model predictions
        if len(self.model_keys) > 1:
            tea_logits = self.tea_model(imgs)
            if isinstance(tea_logits, tuple):  # MIME
                tea_logits = tea_logits[0]
            logits_list = [logits.detach(), tea_logits.detach()]
        else:
            logits_list = [logits.detach()]

        # update state of metric for end of epoch calculations
        for mk, logits_ in zip(self.model_keys, logits_list):
            for lk, target in zip(["gt", "ns"], [mlbl, slbl]):
                self.metrics[f"{mk}{step_key}_{lk}"].update(logits_, target)
                if self.method == "proposed":
                    self.aps[f"{mk}{step_key}_{lk}"].update(logits_, target)
    
    def _gether_predictions_on_step_end_model2(self, batch):
        # assert step_key in ['val', 'test'], 'Please provide correct step key!'
        imgs, mlbl, slbl = batch["image"], batch["label"], batch["singlelabel"]

        logits = self.model2(imgs)
        if isinstance(logits, tuple):  # MIME
            logits = logits[0]

        # update state of metric for end of epoch calculations
        for lk, target in zip(["gt", "ns"], [mlbl, slbl]):
            self.metrics[f"Sval_{lk}_2"].update(logits, target)

    def _calculate_accuracy_on_epoch_end(
        self,
        step_key: typing.Literal["train", "val", "test"],
        record_model: str | None = None,
    ) -> torch.Tensor | list[torch.Tensor] | None:
        assert step_key in ["train", "val", "test"], "Please provide correct step key!"

        AP_record = None
        for mk in self.model_keys:
            for lk in "gt", "ns":
                epoch_metrics = self.metrics[f"{mk}{step_key}_{lk}"].compute()
                self.log_dict(
                    epoch_metrics,
                    on_epoch=True,
                    on_step=False,
                    sync_dist=True,
                )
                self.metrics[f"{mk}{step_key}_{lk}"].reset()

                if self.method == "proposed":
                    aps = self.aps[f"{mk}{step_key}_{lk}"].compute()
                    aps = torch.where(aps.isnan(), torch.tensor(0.0, device=aps.device), aps)
                    mAP = aps.mean()
                    self.aps[f"{mk}{step_key}_{lk}"].reset()

                    if step_key == "train" and mk == record_model and lk == "ns":
                        AP_record = [ap for ap in aps] + [mAP]
                    if step_key == "val" and mk == record_model and lk == "ns":
                        AP_record = mAP

        if step_key == 'train' and self.loss_type == 'AELR' and self.current_epoch >= self.aelr_trigger_epoch:
            pseudo_acc = self.pseudo_acc.compute()
            self.log_dict(
                    pseudo_acc,
                    on_epoch=True,
                    on_step=False,
                    sync_dist=True,
                )
            self.pseudo_acc.reset()
        
        # for monitoring training EMA prediction quality
        if step_key == 'train' and self.loss_type == 'AN' and self.method == 'none':
            stu_ema_acc = self.stu_ema_p_acc.compute()
            self.log_dict(
                    stu_ema_acc,
                    on_epoch=True,
                    on_step=False,
                    sync_dist=True,
                )
            self.stu_ema_p_acc.reset()
        
        # for RCML second model
        if step_key == "val" and self.method == "RCML":
            for lk in "gt", "ns":
                epoch_metrics = self.metrics[f"Sval_{lk}_2"].compute()
                self.log_dict(
                    epoch_metrics,
                    on_epoch=True,
                    on_step=False,
                    sync_dist=True,
                )
                self.metrics[f"Sval_{lk}_2"].reset()

        if record_model is not None:
            return AP_record
