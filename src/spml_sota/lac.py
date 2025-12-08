"""LAC Losses as described in the paper Label-Aware Global Consistency for Multi-Label
Learning with Single Positive Labels (NeurIPS 2022)
Code is adapted from the repo https://github.com/xiemk/SPML-LAC
"""

import logging

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn, optim

from ._lac_model_utils import GroupWiseLinear, build_backbone, build_encoder

FINAL_LR = 1e-6


class LACLoss(nn.Module):
    def __init__(self, temperature: float):
        super(LACLoss, self).__init__()
        self.temperature = temperature

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # left valid labels and features: here labels != 0 only will leave out samples when the queue hasn't been totally upated onece
        labels = labels[labels != 0]
        batch_size = labels.shape[0]
        features = features[:batch_size]

        labels = labels.contiguous().view(-1, 1)

        mask = torch.eq(labels, labels.T).float()

        contrast_count = features.shape[1]
        contrast_feature = torch.cat(torch.unbind(features, dim=1), dim=0)

        anchor_feature = contrast_feature
        anchor_count = contrast_count

        # compute logits
        anchor_dot_contrast = torch.div(torch.matmul(anchor_feature, contrast_feature.T), self.temperature)
        # for numerical stability
        logits_max, _ = torch.max(anchor_dot_contrast, dim=1, keepdim=True)
        logits = anchor_dot_contrast - logits_max.detach()

        # tile mask
        mask = mask.repeat(anchor_count, contrast_count)
        # mask-out self-contrast cases: logits_mask is a diagonal matrix with 0s on the diagonal and 1s elsewhere
        logits_mask = torch.scatter(
            torch.ones_like(mask, device=mask.device),
            1,
            torch.arange(batch_size * anchor_count, device=mask.device).view(-1, 1),
            0,
        )
        mask = mask * logits_mask

        # compute log_prob
        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(1, keepdim=True))

        # compute mean of log-likelihood over positive
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask.sum(1)

        # loss
        loss = -mean_log_prob_pos
        loss = loss.view(anchor_count, batch_size).mean()

        return loss


# # # # # # build model # # # # # #
class LEModel(nn.Module):
    def __init__(self, backbone: nn.Module, encoder: nn.Module, num_class: int, feat_dim: int):
        """The Model from LAC paper

        Args:
            backbone : backbone model
            encoder : encoder model
            num_class : number of classes.
            feat_dim : dimension of features.
        """
        super().__init__()
        self.backbone = backbone
        self.encoder = encoder
        self.num_class = num_class
        self.feat_dim = feat_dim

        hidden_dim = encoder.d_model
        self.query_embed = nn.Embedding(num_class, hidden_dim)
        self.fc = GroupWiseLinear(num_class, hidden_dim, bias=True)
        self.proj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, feat_dim),
        )

    def forward(self, x: torch.Tensor, is_proj: bool = False) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # import ipdb; ipdb.set_trace()
        src, pos = self.backbone(x)

        query_input = self.query_embed.weight
        hs = self.encoder(src, query_input, pos)[0]  # B,K,d

        out = self.fc(hs[-1])

        if is_proj:
            feat = hs[-1]
            batch_size = feat.shape[0]
            feat = torch.cat(
                torch.unbind(feat, dim=0)
            )  #  == (batch_size, num_class, ...)->(batch_size * num_class, ...)
            feat = F.normalize(self.proj(feat), dim=1)  #  == (..., hidden_dim)->(..., feat_dim)
            feat = torch.stack(
                torch.chunk(feat, batch_size, dim=0), dim=0
            )  #  == (batch_size * num_class, ...)->(batch_size, num_class, ...)
            return out, feat
        else:
            return out


def build_LEModel(resnet_model: nn.Module, num_class: int, feat_dim: int, img_size: int) -> LEModel:
    backbone = build_backbone(resnet_model, hidden_dim=feat_dim, img_size=img_size)
    encoder = build_encoder(feat_dim)

    return LEModel(
        backbone=backbone,
        encoder=encoder,
        num_class=num_class,
        feat_dim=feat_dim,
    )


class LACFullLoss(nn.Module):
    def __init__(
        self,
        feat_dim: int,
        temperature: float,
        lac_thresholds: list,
        lac_queue_size: int,
        lac_loss_weights: list[float],  # corresponding to L_plc, L_lac, respectively (weight of L_an=1.0)
    ):
        super(LACFullLoss, self).__init__()
        self.lac_loss = LACLoss(temperature=temperature)

        # LAC hyperparameters
        self.lclp_thresholds = lac_thresholds
        self.loss_weights = lac_loss_weights

        # memory queue | register buffer guarantees that these tensor are on the same device as others
        self.queue_feats: torch.Tensor
        self.queue_labels: torch.Tensor

        self.register_buffer("queue_feats", torch.zeros(lac_queue_size, 2, feat_dim))
        self.register_buffer("queue_labels", torch.zeros(lac_queue_size))

        self.queue_ptr = 0
        self.queue_size = lac_queue_size

    def _cal_pseudo_label_consistency_loss(
        self,
        logits_w: torch.Tensor,
        logits_s: torch.Tensor,
        targets: torch.Tensor,
        threshold: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # pseudo labeling
        pseudo_label = torch.sigmoid(logits_w.detach()) + targets
        pseudo_label_mask = ((pseudo_label >= threshold) | (pseudo_label < (1 - threshold))).float()
        pseudo_label_hard = (pseudo_label >= threshold).float()

        L_plc = (
            F.binary_cross_entropy_with_logits(
                logits_s,
                pseudo_label_hard,
                reduction="none",
            )
            * pseudo_label_mask
        ).sum() / pseudo_label_mask.sum()
        return L_plc, pseudo_label_hard

    def _cal_label_aware_global_consistency_loss(
        self,
        feats_w: torch.Tensor,
        feats_s: torch.Tensor,
        targets: torch.Tensor,
        pseudo_label_hard: torch.Tensor,
    ) -> torch.Tensor:
        # (batch_size, C, feat_dim) -> (batch_size*C, feat_dim)
        feats_w = feats_w.view(-1, feats_w.shape[-1])
        feats_s = feats_s.view(-1, feats_s.shape[-1])
        feats = torch.stack([feats_w, feats_s], dim=1)  # (batch_size*C, 2, feat_dim)

        sequence_code = torch.arange(
            start=1,
            end=(pseudo_label_hard.size(1) + 1),
            step=1,
            device=targets.device,
        ).repeat(targets.shape[0], 1)
        labels = sequence_code * (pseudo_label_hard.bool() | targets.bool())
        labels = labels.view(-1)  # (batch_size*C,)

        # filter positive samples whose labels are not 0 (now, labels are numbered from 1 to num_class)
        positive_pos = (labels != 0).nonzero().squeeze()
        labels = labels[positive_pos]
        feats = feats[positive_pos]

        # *************************compute Lc and update MQ*************************
        self.queue_feats.detach_()
        self.queue_labels.detach_()
        ptr_increase = min(feats.shape[0], self.queue_size)  # the increase cannot be larger then the queue size
        if self.queue_ptr == self.queue_size:
            self.queue_ptr = ptr_increase
        elif self.queue_ptr + ptr_increase > self.queue_size:
            self.queue_ptr = self.queue_size
        else:
            self.queue_ptr = self.queue_ptr + ptr_increase
        self.queue_feats[self.queue_ptr - ptr_increase : self.queue_ptr] = feats
        self.queue_labels[self.queue_ptr - ptr_increase : self.queue_ptr] = labels

        L_lac = self.lac_loss(self.queue_feats, self.queue_labels)
        return L_lac

    def forward(
        self,
        logits: tuple[torch.Tensor, torch.Tensor],
        target: torch.Tensor,
        feats: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        logits_w, logits_s = logits
        L_an = F.binary_cross_entropy_with_logits(logits_w, target, reduction="mean")
        # L_plc
        threshold = self.lclp_thresholds[0] if feats is None else self.lclp_thresholds[1]
        L_plc, pseudo_label_hard = self._cal_pseudo_label_consistency_loss(logits_w, logits_s, target, threshold)
        # L_lac
        if feats is not None:
            feats_w, feats_s = feats
            L_lac = self._cal_label_aware_global_consistency_loss(feats_w, feats_s, target, pseudo_label_hard)
        else:
            L_lac = torch.scalar_tensor(0.0, device=logits[0].device)
        # total loss
        return L_an + self.loss_weights[0] * L_plc + self.loss_weights[1] * L_lac


def forward(
    model: LEModel,
    batch: dict[str, torch.Tensor | tuple[torch.Tensor]],
    is_2nd_stage: bool,
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor] | None]:
    batch_size = batch["image"][0].shape[0]
    inp = torch.cat(batch["image"], dim=0)  # type: ignore
    outs = model(inp, is_2nd_stage)
    if is_2nd_stage:
        logits_w, logits_s = torch.split(outs[0][:], batch_size)
        feats_w, feats_s = torch.split(outs[1][:], batch_size)
        return (logits_w, logits_s), (feats_w, feats_s)
    logits_w, logits_s = torch.split(outs[:], batch_size)
    return (logits_w, logits_s), None


def get_lac_scheduler(
    optimizer: optim.Optimizer,
    schdv: list,
    schdt: str,
    lr: float,
    lac_epochs_1st_stage: int,
    max_epochs: int,
    n_tr_bs: int,
) -> optim.lr_scheduler.LRScheduler:
    logger = logging.getLogger("spml_sota.lac.get_lac_scheduler")
    assert len(schdv) > 0, "Please provide correct scheduler values!"
    if schdt == "step":
        logger.info(f"Initial LR (={lr}) is scheduled to reduce at the {schdv} epochs.")
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, schdv, gamma=0.5)
    elif schdt == "cos":  # [T_warm, T, lr_min] warm-up length, total length of cos scheduler, final lr
        T_warm1 = int(schdv[0])
        T_stage = lac_epochs_1st_stage
        T_warm2 = T_stage + int(schdv[1])
        T = max_epochs  # int(self.schdv[1])
        if len(schdv) >= 3:
            lr_min = schdv[2]
            if len(schdv) > 3:
                logger.info(
                    f"More values than two ({schdv}) are provided for cosine annealing scheduler, only the first two ({schdv[:2]}) are used!"
                )
        else:
            lr_min = FINAL_LR
        logger.info(
            f"Initial LR (={lr}) is scheduled by {schdt} to reduce to {lr_min} in {T} epochs with [0-{T_warm1}] and [{T_stage, T_warm2}] linear warmup stages."
        )
        # lambda_func
        step_warmup1 = T_warm1 * n_tr_bs
        step_total1 = T_stage * n_tr_bs
        step_warmup2 = T_warm2 * n_tr_bs
        step_total = T * n_tr_bs
        lambda_func = lambda step: (
            # Warmup phase: Linearly increase learning rate from warmup_lr to final_lr
            (
                step / step_warmup1
                if step < step_warmup1
                else (
                    # Cosine annealing phase after warmup
                    (
                        lr_min
                        + (1 + np.cos(np.pi * (step - step_warmup1) / (step_total1 - step_warmup1))) * (lr - lr_min) / 2
                    )
                    / lr
                )
            )
            if step < step_total1
            else (
                (step - step_total1) / (step_warmup2 - step_total1)
                if step < step_warmup2 and step > step_total1
                else (
                    # Cosine annealing phase after warmup
                    (
                        lr_min
                        + (1 + np.cos(np.pi * (step - step_warmup2) / (step_total - step_warmup2))) * (lr - lr_min) / 2
                    )
                    / lr
                    if step <= step_total
                    else lr_min / lr
                )
            )
        )
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda_func)
    elif schdt == "exp":
        gamma = schdv[0]
        if len(schdv) > 1:
            logger.info(
                f"More values than one ({schdv}) are provided for exponential scheduler, only the first one ({gamma}) is used!"
            )
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma)
    return scheduler
