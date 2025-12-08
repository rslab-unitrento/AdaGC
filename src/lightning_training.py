#!/usr/bin/env python3
"""
Script of training multilabel models

@author: Liu, Chenying; Perantoni, Gianmarco
"""
import datetime
import logging
import os
import typing

import lightning.pytorch as pl
import numpy as np
import torch
from cvtorchvision import cvtransforms
from lightning.pytorch import callbacks
from lightning.pytorch.loggers.wandb import WandbLogger
from ray.tune.integration.pytorch_lightning import TuneReportCheckpointCallback
from torch.utils import data
from tqdm import tqdm

import adagc_datasets
import models
import wandb


def make_transforms(
    cv_transforms: cvtransforms.Compose | typing.Callable,
) -> typing.Callable[
    [dict[str, torch.Tensor | np.ndarray]],
    dict[str, torch.Tensor | np.ndarray],
]:
    def _transform(
        sample: dict[str, torch.Tensor | np.ndarray],
    ) -> dict[str, torch.Tensor | np.ndarray]:
        sample["image"] = cv_transforms(sample["image"])
        # # NOTE Gianmarco: I noted that changing the key here makes dataloading
        # # to use more RAM, in my cases it was going OOM while without
        # renaming it peaked to ~100GB (with 128GB of RAM) and so worked fine
        # sample["img"] = cv_transforms(sample["image"])
        # sample["mlbl"] = sample["label"]
        # sample["slbl"] = sample["singlelabel"]
        return sample

    return _transform


def observe_label_matrix(
    data_root: str,
    split: typing.Literal["train", "val"] = "train",
    dataset: typing.Literal["BENv1", "BENv2", "AID", "TODO"] = "BENv1",
    use_dominant_labels: bool = False,
    use_manual_single_labels: bool = False,
) -> np.ndarray:
    logger = logging.getLogger("observe_label_matrix")
    single_kind = "dominant" if use_dominant_labels else "random"
    if use_manual_single_labels:
        single_kind = "manual"
    if os.path.exists(labels_path := os.path.join(data_root, f"{split}_{single_kind}_single_labels.npy")):
        logger.info("Loading labels from npy")
        return np.load(labels_path)
    # Load training labels
    logger.info("Loading labels from LMDB")

    match dataset:
        case "BENv1":
            data_class = adagc_datasets.BigEarthNetSingleLabelLMDB_SSL4EO
        case "BENv2":
            data_class = adagc_datasets.BigEarthNetV2LMDB
        case "AID":
            data_class = adagc_datasets.AID_singlelabel
        case _:
            data_class = adagc_datasets.BigEarthNetSingleLabelLMDB_SSL4EO
    training_labels = data_class(
        root=data_root,
        split=split,
        readahead=True,
        use_dominant_labels=use_dominant_labels,
        use_manual_single_labels=use_manual_single_labels,
    )
    train_labels_loader = data.DataLoader(
        training_labels,
        batch_size=512,
        shuffle=False,
        num_workers=(os.cpu_count() or 1) // 2,
        pin_memory=False,
        drop_last=False,
    )
    labels = np.concatenate(
        [sample["singlelabel"].numpy() for sample in tqdm(train_labels_loader, desc=f"[Reading {split} labels]")],
        axis=0,
    )

    np.save(labels_path, labels)
    return labels


def train_multilabel_model(
    model_name: str,
    bands: str,
    optimizer_name: str,
    lr: float,
    loss_type: typing.Literal[  # Add here any implemented method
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
        "AELR-2nets",
        "RCML",
    ],
    method: typing.Literal[  # Add here any implemented method
        "none",
        "BoostLU",
        "LAC",
        "Dist-PU",
        "MIME",
        "RCML",
        "LCR",
        "proposed",
    ],
    schdt: str,
    schdv: list,
    epochs: int,
    dataset: typing.Literal["BENv1", "BENv2", "AID", "TODO"],
    data_root: str,
    batch_size: int,
    num_workers: int,
    accelerator: str,
    num_devices: int,
    num_nodes: int,
    trainer_strategy: str,
    prefetch_factor: int,
    save_dir: str,
    wandb_pjn: str,
    wandb_mode: str,
    wandb_entity: str,
    trial_name: str | None = None,  # if not None, then a ray tuning trial
    save_inv: int = 1,
    use_strong_augmentation: bool = False,
    seed: int = 42,
    seeds: list[int] | None = None,
    hyp: typing.Literal["ns", "gt"] = "ns",
    single_kind: typing.Literal["random", "dominant", "manual"] = "dominant",
    use_manual_single_labels: bool = False, # whether to use manual single labels if available (only for AID dataset)
    use_norm_in_header: bool = False,
    temperature: float = 1,
    use_teacher_model: bool = False,
    ema_alpha: float = 0.999,
    wandb_resume_id: str | None = None,
    resume: str | None = None,
    # use subset for training
    subset_proportion: float = 1.0,
    # AN-LS hyperparameter
    label_smoothing: float = 0.0,
    # WAN hyperparameter
    gamma: float = 0.05,
    # nnPU hyperparameter
    beta: float = 0.0,
    # LL-(R/Ct/Cp) hyperparameter
    delta_rel: float = 0.2,
    # LL-(R/Ct/Cp)/ROLE/BoostLU/GR hyperparameter
    lr_mul_factor: float = 1.0,
    # BoostLU hyperparameters
    boostlu_alpha: float = 5.0,
    # LAC hyperparameters
    lac_temperature: float = 0.5,
    lac_epochs_1st_stage: int = 10,
    lac_thresholds: list[float] = [0.6, 0.9],
    lac_queue_size: int = 512,
    lac_loss_weights: list[float] = [1.0, 1.0],
    # GRLoss hyperparameters
    gr_linear_init: int = 0,  # length of the early learning stage
    gr_beta: list = [0.1],  # [w_0,w_max,b_0,b_max]
    gr_alpha: list = [0.1],  # [mu_0,sigma_0,mu_max,sigma_max]
    gr_q: list = [0.5, 0.5],  # [q2,q3]
    # dist-PU hyperparameters
    dpu_prior: list | None = None,  # class priors required by LabelDistributionLoss
    dpu_warmup_length: int = 10,  # warmup stage length
    dpu_warmup_mu: float = 0.1,  # mu used in the warmup stage (corresponding to co_mu in the original code)
    dpu_base_entropy: float = 0.1,  # initial entropy weight used after warmup stage (corresponding to co_entropy in the original code)
    dpu_mixup_mu: float = 0.1,  # mu used to weight the mixup loss
    dpu_mixup_entropy: float = 0.1,  # entropy weight used in the mixup loss
    dpu_mixup_alpha: float = 6.0,  # mixup alpha
    # ELR hyperparameters
    elr_lambda: float = 0.5,
    elr_adaptive_lambda: bool = False,
    elr_adaptive_sigmoidc: float = 5.0,
    elr_lambda_min: float = 1.0,
    elr_beta: float = 0.3,
    elr_adaptive_beta: bool = False,
    elr_beta_max: float = 1.0,
    elr_gamma: float = 0.5,
    elr_remove_positive: bool = True,
    elr_mixup_alpha: float = 0,
    elr_use_student_ema_labels: bool = True,
    elrh_negative_threshold: float = 0.3,
    aelr_trigger_epoch: int = 0,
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
    # MIME hyperparameters
    mime_beta: float = 0.001,
    mime_tau: float = 0.8,
    mime_epochs_warmup: int = 30,
    mime_latent_prior: bool = False,
    # adaptive detection hyperparameter
    proposed_check_buffer: int = 0,
    proposed_smooth_buffer: int = 0,  # for smoothening the mAP values
    metric_columns: list[str] | None = None,
    **kwargs,
) -> None:
    t0 = datetime.datetime.now().replace(microsecond=0)
    if trial_name is not None:  # avoid printing stuff during ray tuning
        logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)  # Turn off lightining cli logs
        logging.getLogger("lightning.fabric.utilities.seed").setLevel(logging.ERROR)  # Turn off lightining cli logs

    if seeds is None:
        seeds = [seed]
    print(f"Training with seeds: {seeds}")

    for seed in seeds:
        np.random.seed(seed)
        # 1 - logging
        logger = logging.getLogger(f"lightning_training.train_multilabel_model")

        # # # # # you can replace any logger you like # # # # #
        # e.g., Neptune: https://lightning.ai/docs/pytorch/stable/api/lightning.pytorch.loggers.neptune.html#module-lightning.pytorch.loggers.neptune
        # wandb
        if dataset == "AID":
            if hyp=='gt':
                tmp = ''
            else:
                tmp = 'manu' if use_manual_single_labels else 'rand'         
        elif dataset[:3] == "BEN":
            tmp = f"{single_kind[:4]}"
        else:
            tmp = '' 
        if subset_proportion < 1.0:
            group_name = f"Sub_{dataset}{tmp}_{loss_type}"
        else:
            group_name = f"{dataset}{tmp}_{loss_type}"
        if method != "none":
            group_name += f"_{method}"
        if use_teacher_model:
            group_name += f"_tea{ema_alpha}"
        group_name += f"_hyp_{hyp}"
        if not use_strong_augmentation:
            group_name += "_weakA"
        if use_norm_in_header or temperature != 1:
            group_name += "_mNorm" if use_norm_in_header else "_mnoNorm"
            group_name += f"_t{temperature}"
        if loss_type in ["ELR", "ROLE"]:
            group_name += "_fix"
        if schdt != "none":
            group_name += f"_{schdt}{schdv[0]}"

        job_type = f"{model_name}_lr{lr}"
        if lr_mul_factor != 1:
            job_type += f"_mul{lr_mul_factor}"
        if method == "BoostLU":
            job_type += f"_alpha{int(boostlu_alpha)}"
        if method == "RCML":
            job_type += f"_s{rcml_start}_e{rcml_end}_a{rcml_miss_alpha}_l2_{rcml_lambda2}_l3_{rcml_lambda3}"
        if method == "LCR":
            job_type += f"_a{lcr_alpha}_{lcr_similarity_type[:3]}"
            if lcr_similarity_normalize:
                job_type += "_norm"
        if method == "proposed":
            job_type += f"_buff{proposed_check_buffer}"
            if proposed_smooth_buffer > 0:
                job_type += f"s{proposed_smooth_buffer}"
            elif proposed_smooth_buffer < 0:
                proposed_smooth_buffer = 0
        if "ELR" in loss_type:
            if elr_adaptive_lambda:
                job_type += f"_elr{elr_lambda}c{elr_adaptive_sigmoidc}m{elr_lambda_min}"
            else:
                job_type += f"_elr{elr_lambda}"
            if elr_adaptive_beta:
                job_type += f"B{elr_beta}c{elr_adaptive_sigmoidc}m{elr_beta_max}"
            else:
                job_type += f"B{elr_beta}"
        if "AELR" in loss_type:
            if method != "proposed":
                job_type += f"_tri{aelr_trigger_epoch}"
            if elr_mixup_alpha > 0:
                job_type += f"_mixupa{elr_mixup_alpha}"
            job_type += f"_g{elr_gamma}"
            if not elr_use_student_ema_labels:
                job_type += "_pureStu"
            if loss_type == "AELR-wHard":
                group_name += f"_n{elrh_negative_threshold}"
            else:
                if not elr_remove_positive:
                    group_name += "_wAll"
        if method == "LCR": group_name += f'_{lcr_clip_type}'

        job_type += f"_E{epochs}"
        save_path = os.path.join(save_dir, group_name, job_type)

        os.environ["WANDB_MODE"] = wandb_mode
        if trial_name is not None:  # ie, during Ray hyperparameter tuning
            os.environ["WANDB_SILENT"] = "true"  # during meta-parameter tuning let only Ray to output stuff
        else:
            save_path = os.path.join(save_path, f"b{batch_size}_s{seed}")
        if os.path.exists(save_path):
            # delete previous results
            os.system(f"rm -rf {save_path}")
        os.makedirs(save_path, exist_ok=True)
        wandb_logger = WandbLogger(
            project=wandb_pjn,
            entity=wandb_entity,
            group=group_name,
            job_type=job_type,
            name=trial_name if trial_name is not None else f"b{batch_size}_s{seed}",
            save_dir=save_path,
            id=wandb_resume_id,
            resume="must" if wandb_resume_id is not None else "never",
        )

        # 2 - load the dataset
        # transforms
        if method == "LAC":
            # for LAC, we use weak and strong augmentations for each image
            train_transform = make_transforms(
                adagc_datasets.TransformUnlabeled_WS(
                    resize=dataset in ["BENv2", "AID"],
                    required_resize=512 if dataset == "AID" else -1,
                )
            )
        elif loss_type == "AELR-test":
            train_transform = adagc_datasets.MultiBandRandAugment(num_ops=2, num_extra=2)
        elif loss_type == "AELR-2view":
            train_transform = adagc_datasets.MultiBandRandAugment_with_weak(num_ops=2, num_outs=1)
        else:
            if use_strong_augmentation:
                train_transform = adagc_datasets.MultiBandRandAugment(
                    num_ops=2, resize=dataset == "BENv2" and method == "MIME", required_resize=512 if dataset == "AID" else -1
                )
            else:
                train_transform = make_transforms(
                    cvtransforms.Compose(
                        [
                            cvtransforms.RandomHorizontalFlip(),
                            cvtransforms.RandomVerticalFlip(),
                            (
                                adagc_datasets.Resize((128, 128))
                                if dataset == "BENv2" and method == "MIME"
                                else (adagc_datasets.Resize((512, 512)) if dataset=='AID' else cvtransforms.Lambda(lambda x: x))
                            ),
                            cvtransforms.ToTensor(),
                        ]
                    )
                )

        val_transform = make_transforms(
            cvtransforms.Compose(
                [
                    (
                        adagc_datasets.Resize((128, 128))
                        if dataset == "BENv2" and method in ["MIME", "LAC"]
                        else (adagc_datasets.Resize((512, 512)) if dataset=='AID' else cvtransforms.Lambda(lambda x: x))
                    ),
                    cvtransforms.ToTensor(),
                ]
            )
        )

        # dataset
        match dataset:
            case "BENv1":
                data_class = adagc_datasets.BigEarthNetSingleLabelLMDB_SSL4EO
            case "BENv2":
                data_class = adagc_datasets.BigEarthNetV2LMDB
            case "AID":
                data_class = adagc_datasets.AID_singlelabel
            case _:
                data_class = adagc_datasets.BigEarthNetSingleLabelLMDB_SSL4EO

        dataset_tr = data_class(
            root=data_root,
            split="train",
            bands=bands,
            transforms=train_transform,
            use_dominant_labels=single_kind == "dominant",
            use_manual_single_labels=use_manual_single_labels,
        )

        dataset_val = data_class(
            root=data_root,
            split="val",
            bands=bands,
            transforms=val_transform,
            readahead=True,
            use_dominant_labels=single_kind == "dominant",
            use_manual_single_labels=use_manual_single_labels,
        )
        if trial_name is None:
            dataset_ts = data_class(
                root=data_root,
                split="test",
                bands=bands,
                transforms=val_transform,
                readahead=True,
                use_dominant_labels=single_kind == "dominant",
            )
            print(f"Test dataset size: {len(dataset_ts)}")
        len_tr_dataset = len(dataset_tr)
        C = dataset_tr.num_classes

        tr_single_labels = None
        # subset the datasets
        if subset_proportion < 1.0:
            logger.info(f"Using subsets for training and validation: subset proportion = {subset_proportion}")
            # if os.path.exists(subset_path := os.path.join(data_root, f"train_subset_{subset_proportion}_seed{seed}.npy")):
            if os.path.exists(
                subset_path := os.path.join(data_root, f"train_subset_{subset_proportion}_seed{seed}_{single_kind}.npy")
            ):
                selected = np.load(subset_path)
            else:
                tr_single_labels = observe_label_matrix(
                    data_root,
                    dataset=dataset,
                    use_dominant_labels=single_kind == "dominant",
                    use_manual_single_labels=use_manual_single_labels,
                )
                selected = []
                for label in range(C):

                    label_indices = np.where(tr_single_labels[:, label] == 1)[0]
                    selected.extend(
                        np.random.choice(
                            label_indices,
                            int(subset_proportion * len(label_indices)),
                            replace=False,
                        ).tolist()
                    )
                np.save(subset_path, selected)
            dataset_tr = data.Subset(dataset_tr, selected)

            if os.path.exists(
                subset_path := os.path.join(data_root, f"val_subset_{subset_proportion}_seed{seed}_{single_kind}.npy")
            ):
                selected = np.load(subset_path)
            else:
                val_single_labels = observe_label_matrix(
                    data_root,
                    "val",
                    dataset=dataset,
                    use_dominant_labels=single_kind == "dominant",
                    use_manual_single_labels=use_manual_single_labels,
                )
                selected = []
                for label in range(C):

                    label_indices = np.where(val_single_labels[:, label] == 1)[0]
                    selected.extend(
                        np.random.choice(
                            label_indices,
                            int(subset_proportion * len(label_indices)),
                            replace=False,
                        ).tolist()
                    )
                np.save(subset_path, selected)
            dataset_val = data.Subset(dataset_val, selected)
        logger.info(f"Training dataset size: {len(dataset_tr)}, Validation dataset size: {len(dataset_val)}")

        # dataloaders
        train_loader = data.DataLoader(
            dataset_tr,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            pin_memory=False,
            drop_last=method != "dist-PU",  # required to be False for dist-PU
        )
        val_loader = data.DataLoader(
            dataset_val,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            pin_memory=False,
            drop_last=False,
        )
        if trial_name is None:
            test_loader = data.DataLoader(
                dataset_ts,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                prefetch_factor=prefetch_factor,
                pin_memory=False,
                drop_last=False,
            )

        # 3 - define the model
        torch.set_float32_matmul_precision("high")
        if bands == "s1":
            n_channels = 2
        elif bands == "s2":
            n_channels = 12
        elif bands == "rgb":
            n_channels = 3
        else:
            n_channels = 14
        img_size = dataset_val[0]["image"].shape[-1]
        n_tr_bs = len(train_loader) // (num_devices * num_nodes)

        # Gianmarco NOTE: Please add to the list the methods that require a
        # precomputed observed label matrix (to initialize pseudo-labels)
        if loss_type in ["ROLE", "LL-R", "LL-Ct", "LL-Cp", "MIME", "MIME-AELR", "Dist-PU"] and tr_single_labels is None:
            tr_single_labels = observe_label_matrix(
                data_root,
                dataset=dataset,
                use_dominant_labels=single_kind == "dominant",
                use_manual_single_labels=use_manual_single_labels,
            )

        # Reproducible model initialization, data sampling and data augmentations
        # Also makes meta-parameter search more robust as model initialization, data
        # sampling and data augmentations do not change when testing different meta-
        # parameters
        pl.seed_everything(seed=seed, workers=True)
        if loss_type == "AELR-2nets":
            model_class = models.MultiLabelResNet_AELR_2nets
        else:
            model_class = models.MultiLabelResNet
        model = model_class(
            dataset_name=dataset,
            n_classes=C,
            model_name=model_name,
            n_channels=n_channels,
            img_size=img_size,
            n_tr_bs=n_tr_bs,
            optimizer_name=optimizer_name,
            lr=lr,
            schdt=schdt,
            schdv=schdv,
            epochs=epochs,
            loss_type=loss_type,
            method=method,
            use_norm_in_header=use_norm_in_header,
            temperature=temperature,
            use_gt_labels=(hyp == "gt"),
            observed_label_matrix=tr_single_labels,  # type: ignore
            use_teacher_model=use_teacher_model,
            ema_alpha=ema_alpha,
            label_smoothing=label_smoothing,
            gamma=gamma,
            beta=beta,
            delta_rel=delta_rel,
            lr_mul_factor=lr_mul_factor,
            boostlu_alpha=boostlu_alpha,
            gr_linear_init=gr_linear_init,
            gr_beta=gr_beta,
            gr_alpha=gr_alpha,
            gr_q=gr_q,
            lac_epochs_1st_stage=lac_epochs_1st_stage,
            lac_temperature=lac_temperature,
            lac_thresholds=lac_thresholds,
            lac_queue_size=lac_queue_size,
            lac_loss_weights=lac_loss_weights,
            dpu_prior=dpu_prior,
            dpu_warmup_length=dpu_warmup_length,
            dpu_warmup_mu=dpu_warmup_mu,
            dpu_base_entropy=dpu_base_entropy,
            dpu_mixup_mu=dpu_mixup_mu,
            dpu_mixup_entropy=dpu_mixup_entropy,
            dpu_mixup_alpha=dpu_mixup_alpha,
            elr_lambda=elr_lambda,
            elr_adaptive_lambda=elr_adaptive_lambda,
            elr_adaptive_sigmoidc=elr_adaptive_sigmoidc,
            elr_lambda_min=elr_lambda_min,
            elr_beta=elr_beta,
            elr_adaptive_beta=elr_adaptive_beta,
            elr_beta_max=elr_beta_max,
            elr_gamma=elr_gamma,
            elr_remove_positive=elr_remove_positive,
            elr_num_samples=len_tr_dataset,
            elr_mixup_alpha=elr_mixup_alpha,
            elr_use_student_ema_labels=elr_use_student_ema_labels,
            elrh_negative_threshold=elrh_negative_threshold,
            rcml_start=rcml_start,
            rcml_end=rcml_end,
            rcml_miss_alpha=rcml_miss_alpha,
            rcml_lambda2=rcml_lambda2,
            rcml_lambda3=rcml_lambda3,
            rcml_sigma=rcml_sigma,
            lcr_clip_type=lcr_clip_type,
            lcr_alpha=lcr_alpha,
            lcr_similarity_type=lcr_similarity_type,
            lcr_similarity_normalize=lcr_similarity_normalize,
            mime_beta=mime_beta,
            mime_tau=mime_tau,
            mime_latent_prior=mime_latent_prior,
            aelr_trigger_epoch=aelr_trigger_epoch,
            mime_epochs_warmup=mime_epochs_warmup,
            proposed_check_buffer=proposed_check_buffer,
            proposed_smooth_buffer=proposed_smooth_buffer,
            save_path=os.path.join(save_path, "checkpoints"),
        )

        # 4 - train the model
        logger.info("Training the model...")
        callbacks_list = []
        if trial_name is None:
            callbacks_list += [
                callbacks.ModelCheckpoint(
                    dirpath=os.path.join(save_path, "checkpoints"),
                    filename="{epoch}-{step}-{Sval_gt_mAP:.4f}",
                    monitor="Sval_gt_mAP",
                    save_top_k=1,
                    mode="max",
                    every_n_epochs=save_inv,
                ),
                callbacks.ModelCheckpoint(
                    dirpath=os.path.join(save_path, "checkpoints"),
                    filename="{epoch}-{step}-{Sval_ns_mAP:.4f}",
                    monitor="Sval_ns_mAP",
                    save_top_k=1,
                    mode="max",
                    every_n_epochs=save_inv,
                ),
                callbacks.ModelCheckpoint(
                    dirpath=os.path.join(save_path, "checkpoints"),
                    filename="last-{epoch}-{step}",
                    save_last=True,
                ),
            ]
        else:
            if metric_columns is None:
                logger.error("metric_columns cannot be None when tuning with ray")
                raise ValueError("metric_columns cannot be None when tuning with ray")
            callbacks_list = [  # Ray tune callback to allow metric monitoring
                TuneReportCheckpointCallback(
                    {metric: metric for metric in metric_columns},
                    on="validation_end",
                    save_checkpoints=False,
                ),
            ]

        if use_teacher_model and trial_name is None:
            callbacks_list += [
                callbacks.ModelCheckpoint(
                    dirpath=os.path.join(save_path, "checkpoints"),
                    filename="{epoch}-{step}-{Tval_gt_mAP:.4f}",
                    monitor="Tval_gt_mAP",
                    save_top_k=1,  # Save all models
                    mode="max",
                    every_n_epochs=save_inv,
                ),
                callbacks.ModelCheckpoint(
                    dirpath=os.path.join(save_path, "checkpoints"),
                    filename="{epoch}-{step}-{Tval_ns_mAP:.4f}",
                    monitor="Tval_ns_mAP",
                    save_top_k=proposed_check_buffer + 1 if method == "proposed" else 1,
                    mode="max",
                    every_n_epochs=save_inv,
                ),
            ]
        elif use_teacher_model:
            callbacks_list += [
                callbacks.ModelCheckpoint(
                    dirpath=os.path.join(save_path, "checkpoints"),
                    filename="{epoch}-{step}-{Tval_ns_mAP:.4f}",
                    monitor="Tval_ns_mAP",
                    save_top_k=proposed_check_buffer + 1 if method == "proposed" else 1,
                    mode="max",
                    every_n_epochs=save_inv,
                ),
            ]

        # training
        trainer = pl.Trainer(
            accelerator=accelerator,
            devices=num_devices,
            num_nodes=num_nodes,
            strategy=trainer_strategy,
            precision="16-mixed",
            max_epochs=epochs if method != "proposed" else epochs + proposed_check_buffer + proposed_smooth_buffer//2,
            # vvv if not proposed method and in hyp params tuning, then validate only at the end of the tuning trial
            check_val_every_n_epoch=1 if method == "proposed" or trial_name is None else epochs,
            logger=wandb_logger,
            log_every_n_steps=1,
            enable_progress_bar=trial_name is None,
            callbacks=callbacks_list,  # type: ignore
            gradient_clip_val=0.5 if loss_type in ["MIME", "GR"] else None,
        )
        trainer.fit(model, train_loader, val_loader, ckpt_path=resume)

        if trial_name is None:
            for callback in callbacks_list:
                ckpt_path = None
                if hasattr(callback, "best_model_path") and os.path.exists(callback.best_model_path):
                    ckpt_path = callback.best_model_path
                elif hasattr(callback, "last_model_path") and os.path.exists(callback.last_model_path):
                    ckpt_path = callback.last_model_path

                if ckpt_path is not None:
                    print(f"Testing from checkpoint: {ckpt_path}")
                    trainer.test(model, test_loader, ckpt_path)
                else:
                    print(f"No checkpoint found for callback: {callback}")

        t1 = datetime.datetime.now().replace(microsecond=0)
        logger.info(f"Training is finished|Total spent time:{t1-t0}!")
        wandb.finish()
