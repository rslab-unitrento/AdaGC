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
from models.utils import ResModel, create_ema_model, update_ema_variables
from spml_sota.mixup import mixup_data_xy

MODEL_LIST = {"resnet18", "resnet34", "resnet50", "resnet101", "resnet152"}
FEAT_DIM = {
    "resnet18": 512,
    "resnet34": 512,
    "resnet50": 2048,
    "resnet101": 2048,
    "resnet152": 2048,
}
THRESHOLD = 0.5
PRIOR = [  #  true prior vector.  Prior of each binary label.
    0.14380319,
    0.02292219,
    0.37225013,
    0.05881459,
    0.18903205,
    0.1984983,
    0.24939283,
    0.05854762,
    0.27220008,
    0.32098852,
    0.34086653,
    0.02470569,
    0.03128719,
    0.28770648,
    0.00443835,
    0.04308571,
    0.00384508,
    0.13107028,
    0.1450305,
]
EXPECTED_POS_LABELS = 2.9


class MultiLabelResNet_AELR_2nets(pl.LightningModule):
    def __init__(
        self,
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
        ] = "AELR-2nets",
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
        use_gt_labels: bool = False,
        use_teacher_model: bool = True,
        elr_lambda: float = 0.5,
        elr_beta: float = 0.3,
        elr_gamma: float = 0.5,
        elr_remove_positive: bool = True,
        elr_num_samples: int = -1,
        elr_mixup_alpha: float = 0,
        aelr_trigger_epoch: int = 0,
        # for adaptive detection
        proposed_check_buffer: int = 0,
        save_path: str | None = None,  # for saving accuracies
        # for saving test predictions
        test_path: str | None = None,
        **kwargs,
    ):
        """BinaryResNet Module.

        Args:
            # for model setup
            - n_classes:  Number of labels in the multi-label scenario
            - model_name: Name of the model to use. Currently supported: resnet18, resnet34, resnet50, resnet101, resnet152
            - n_channels: Number of channels in the input images

            # for optimization
            - optimizer_name: Name of the optimizer to use. Currently supported: Adam, SGD
            - lr: Learning rate for the optimizer
            - schdt: Scheduler type. Currently supported: none, step, cos, exp
            - schdv: Scheduler values.
                * For step, it is a list of epochs to reduce the learning rate.
                * For cos, it is a list of two values: T (required) and final_lr (optional).
                * For exp, it is a list of one value: gamma
            - epochs: Number of epochs to train the model

            # for saving
            - n_tr_b: Number of training batches. Required for saving the batch-wise accuracies, i.e., when save_path is not None.
            - save_path: Directory to save the accuracies. If None, accuracies will not be saved.

            # for EMA
            - use_teacher_model: Whether to construct and update the teacher with EMA. Default is True.
        """
        super().__init__()
        self.clilogger = logging.getLogger("models.MultiLabelResNet")
        assert loss_type in [
            "AELR-2nets",
        ], "Invalid loss type in the MultiLabelResNet_AELR_2nets module"
        assert not use_gt_labels, "GT labels are not supported in the MultiLabelResNet_AELR_2nets module"
        assert method in [
            "none",
            "proposed",
        ], "Invalid method in the MultiLabelResNet_AELR_2nets module"
        assert use_teacher_model, "Teacher model is required in the MultiLabelResNet_AELR_2nets module"
        self.use_gt_labels = use_gt_labels
        self.loss_type = loss_type
        self.method = method
        # target class
        self.n_classes = n_classes
        # image size and training batch size
        self.img_size = img_size
        self.n_tr_bs = n_tr_bs
        hyperparameters = ["lr"]
        # Create student models
        if model_name not in MODEL_LIST:
            raise ValueError(f"Model name must be one of {MODEL_LIST}, got {model_name}")
        self.model1 = ResModel(
            timm.create_model(model_name, in_chans=n_channels, num_classes=self.n_classes),
            use_norm_in_header=use_norm_in_header,
            temperature=temperature,
        )
        self.model2 = ResModel(
            timm.create_model(model_name, in_chans=n_channels, num_classes=self.n_classes),
            use_norm_in_header=use_norm_in_header,
            temperature=temperature,
        )
        # Create AELR-plus loss module for co-teaching training
        self.loss_module = spml_sota.elr.Adaptive_ELR_plus_loss(
            num_examp=elr_num_samples,
            num_classes=self.n_classes,
            elr_beta=elr_beta,
            elr_lambda=elr_lambda,
            elr_gamma=elr_gamma,
            elr_remove_positive=elr_remove_positive,
        )
        self.elr_mixup_alpha = elr_mixup_alpha
        hyperparameters.append("elr_beta")
        hyperparameters.append("elr_lambda")
        hyperparameters.append("elr_mixup_alpha")
        hyperparameters.append("elr_remove_positive")
        # trigger corresponding method
        match self.method:
            case "none":
                self.aelr_trigger_epoch = aelr_trigger_epoch
                hyperparameters.append("aelr_trigger_epoch")
            case "proposed":
                # setting variables for adaptive detection according to val_ns_mAP
                self.val_maps = []
                self.check_buffer = proposed_check_buffer
                self.aelr_trigger_epoch = epochs
                self.save_path = save_path
            case _:
                raise ValueError(f"{self.method} is not valid")
        # create teacher models
        self.tea_model1 = create_ema_model(self.model1)
        self.tea_model2 = create_ema_model(self.model2)
        self.ema_alpha = ema_alpha
        # optimizer
        self.optimizer_name = optimizer_name
        # learning rate
        self.lr = lr
        # scheduler
        self.schdt = schdt  # scheduler type
        self.schdv = schdv  # scheduler values
        # others
        self.max_epochs = epochs
        self.model_keys = ["S", "T"]
        # accuracy metrics
        # - AP metric
        ap = cls_metrics.MultilabelAveragePrecision(num_labels=n_classes, average="none", thresholds=None)
        # - others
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
        self.metrics = nn.ModuleDict(metrics)
        self.aps = nn.ModuleDict(aps)

        self.save_hyperparameters(*hyperparameters)
        self.test_path = test_path

    def forward(self, imgs, model):
        # Forward function that is run when visualizing the graph
        logits = model(imgs)
        logits = torch.clamp(logits, min=-32, max=32)  # clip logits to improve numerical stability
        return logits

    def configure_optimizers(self):
        params = self.parameters()
        # We will support Adam or SGD as optimizers.
        if self.optimizer_name == "adam":
            # AdamW is Adam with a correct implementation of weight decay (see here
            # for details: https://arxiv.org/pdf/1711.05101.pdf)
            optimizer = optim.AdamW(params, lr=self.lr, weight_decay=1e-8)  # 0.1?
        elif self.optimizer_name == "sgd":
            optimizer = optim.SGD(params, lr=self.lr, momentum=0.9, weight_decay=1e-4)
        else:
            raise ValueError(f'Unknown optimizer: "{self.optimizer_name}"')

        # scheduler
        if self.schdt == "none":
            return optimizer
        else:
            scheduler = self._get_scheduler(optimizer)
            return {"optimizer": optimizer, "lr_scheduler": scheduler}

    # # Training steps
    def training_step(self, batch, batch_idx):
        # "batch" is the output of the training data loader.
        imgs, mlbl, slbl = (
            batch["image"],
            batch["label"],
            batch["singlelabel"],
        )  # labels should be float
        third_arg = batch["id"]
        loss, bce_loss, elr_reg = 0.0, 0.0, 0.0
        tea_logits_all = []
        for mi, (model, tea_model) in enumerate(zip([self.model1, self.model2], [self.tea_model2, self.tea_model1])):
            if "AELR" in self.loss_type and self.elr_mixup_alpha > 0 and self.current_epoch >= self.aelr_trigger_epoch:
                imgs_mix, slbl_mix, lam, mix_ind = mixup_data_xy(imgs, slbl, alpha=self.elr_mixup_alpha)
                logits = self.forward(imgs_mix, model)
                target = slbl_mix
                mixup_l = lam
                mixup_ind = mix_ind
                logits_org = self.forward(imgs, model)
                preds = torch.sigmoid(logits_org).detach()
            else:
                logits = self.forward(imgs, model)
                target = slbl
                mixup_l = 1
                mixup_ind = None
                preds = torch.sigmoid(logits).detach()

            # teacher model predictions
            tea_logits = tea_model(imgs)
            tea_logits_all.append(torch.sigmoid(tea_logits.detach()))

            # calculate loss
            trigger = self.current_epoch >= self.aelr_trigger_epoch
            loss_, bce_loss_, elr_reg_ = self.loss_module(
                mi + 1, logits, tea_logits, third_arg, target, preds, trigger, mixup_l, mixup_ind
            )
            loss += loss_
            bce_loss += bce_loss_
            elr_reg += elr_reg_

        logits_list = [logits.detach(), (tea_logits_all[0] + tea_logits_all[1]) / 2]

        return dict(
            loss=loss,
            bce_loss=bce_loss,
            elr_reg=elr_reg,
            **{k: v for k, v in zip(self.model_keys, logits_list)},
        )

    def on_train_batch_end(self, outputs: dict[str, torch.Tensor], batch, batch_idx):
        # update state of metric for end of epoch calculations
        for mk in self.model_keys:
            for lk, target in zip(["gt", "ns"], [batch["label"], batch["singlelabel"]]):
                self.metrics[f"{mk}train_{lk}"].update(outputs[mk], target)
                self.aps[f"{mk}train_{lk}"].update(outputs[mk], target)

        # log loss
        # self.log("train_loss", outputs["loss"], on_step=True, on_epoch=False, sync_dist=True)
        self.log("train_loss", outputs["loss"].item(), on_step=True, on_epoch=False, sync_dist=True)
        # self.log("train_bce_loss", outputs["bce_loss"], on_step=True, on_epoch=False, sync_dist=True)
        # self.log("train_elr_reg", outputs["elr_reg"], on_step=True, on_epoch=False, sync_dist=True)
        self.log("train_bce_loss", outputs["bce_loss"].item(), on_step=True, on_epoch=False, sync_dist=True)
        self.log("train_elr_reg", outputs["elr_reg"].item(), on_step=True, on_epoch=False, sync_dist=True)

    def on_train_epoch_start(self):
        if self.method == "proposed" and self.current_epoch < self.aelr_trigger_epoch:
            # check the buffer
            if len(self.val_maps) >= self.check_buffer:
                if self.val_maps[-self.check_buffer] == max(self.val_maps):
                    self.aelr_trigger_epoch = self.current_epoch
                    resume_epoch = self.current_epoch - self.check_buffer
                    chk_path = self.save_path
                    all_files = os.listdir(chk_path)
                    for file in all_files:
                        if f"epoch={resume_epoch}-" in file:
                            chk_fpath = os.path.join(chk_path, file)  # type: ignore
                            break
                    # resume models
                    stat_dict = torch.load(chk_fpath, map_location=self.device)["state_dict"]
                    model1_states = stat_dict.copy()
                    model2_states = stat_dict.copy()
                    tea_model1_states = stat_dict.copy()
                    tea_model2_states = stat_dict.copy()
                    for k in stat_dict.keys():
                        if k.startswith("model1."):
                            model1_states[k[len("model1.") :]] = stat_dict[k]
                        if k.startswith("model2."):
                            model2_states[k[len("model2.") :]] = stat_dict[k]
                        if k.startswith("tea_model1."):
                            tea_model1_states[k[len("tea_model1.") :]] = stat_dict[k]
                        if k.startswith("tea_model2."):
                            tea_model2_states[k[len("tea_model2.") :]] = stat_dict[k]
                        model1_states.pop(k)
                        model2_states.pop(k)
                        tea_model1_states.pop(k)
                        tea_model2_states.pop(k)
                    self.model1.load_state_dict(model1_states)
                    self.model2.load_state_dict(model2_states)
                    self.tea_model1.load_state_dict(tea_model1_states)
                    self.tea_model2.load_state_dict(tea_model2_states)
                    self.loss_module.labels1 = stat_dict["loss_module.labels1"]
                    self.loss_module.labels2 = stat_dict["loss_module.labels2"]
                    self.clilogger.info(
                        f"Triggering AELR at epoch {self.current_epoch} but "
                        f"resume from {resume_epoch} "
                        f"(best:{self.val_maps[-self.check_buffer]}, "
                        f"current:{self.val_maps[-1]})."
                    )
                    print("resume from:", chk_fpath)

    def on_train_epoch_end(self):
        self._calculate_accuracy_on_epoch_end("train")

    # for updating the teacher model with EMA
    def optimizer_step(self, *args, **kwargs):
        super().optimizer_step(*args, **kwargs)
        if len(self.model_keys) > 1:
            update_ema_variables(self.model1, self.tea_model1, self.ema_alpha)
            update_ema_variables(self.model2, self.tea_model2, self.ema_alpha)

    # # Validation steps
    def validation_step(self, batch, batch_idx):
        self._gether_predictions_on_step_end(batch, "val")

    def on_validation_epoch_end(self):
        map = self._calculate_accuracy_on_epoch_end("val", record_model="T")
        self.val_maps.append(map)

    # # Test steps
    def test_step(self, batch, batch_idx):
        self._gether_predictions_on_step_end(batch, "test")

    def on_test_epoch_end(self):
        self._calculate_accuracy_on_epoch_end("test")

    # auxiliary functions
    def _get_scheduler(self, optimizer):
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
            if T < self.max_epochs:
                lambda_func = lambda epoch: (
                    (final_lr + (1 + np.cos(np.pi * (epoch / T))) * (self.lr - final_lr) / 2) / self.lr
                    if epoch < T
                    else final_lr / self.lr
                )
                scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda_func)
            else:
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T, eta_min=final_lr)
        elif self.schdt == "exp":
            gamma = self.schdv[0]
            if len(self.schdv) > 1:
                self.clilogger.info(
                    f"More values than one ({self.schdv}) are provided for exponential scheduler, only the first one ({gamma}) is used!"
                )
            scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma)
        return scheduler

    def _gether_predictions_on_step_end(self, batch, step_key: typing.Literal["val", "test"]):
        # assert step_key in ['val', 'test'], 'Please provide correct step key!'
        imgs, mlbl, slbl = batch["image"], batch["label"], batch["singlelabel"]

        logits = torch.sigmoid(self.model1(imgs))
        logits = (logits + torch.sigmoid(self.model2(imgs))) / 2
        # teacher model predictions
        if len(self.model_keys) > 1:
            tea_logits = torch.sigmoid(self.tea_model1(imgs))
            tea_logits = (tea_logits + torch.sigmoid(self.tea_model2(imgs))) / 2
            logits_list = [logits.detach(), tea_logits.detach()]
        else:
            logits_list = [logits.detach()]

        # update state of metric for end of epoch calculations
        for mk, logits_ in zip(self.model_keys, logits_list):
            for lk, target in zip(["gt", "ns"], [mlbl, slbl]):
                self.metrics[f"{mk}{step_key}_{lk}"].update(logits_, target)
                self.aps[f"{mk}{step_key}_{lk}"].update(logits_, target)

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
                aps = self.aps[f"{mk}{step_key}_{lk}"].compute()
                aps = torch.where(aps.isnan(), torch.tensor(0.0, device=aps.device), aps)
                mAP = aps.mean()
                self.aps[f"{mk}{step_key}_{lk}"].reset()

                if step_key == "train" and mk == record_model and lk == "ns":
                    AP_record = [ap for ap in aps] + [mAP]
                if step_key == "val" and mk == record_model and lk == "ns":
                    AP_record = mAP

        if record_model is not None:
            return AP_record
