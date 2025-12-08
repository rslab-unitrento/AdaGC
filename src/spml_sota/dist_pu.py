import logging
import math
import typing

import numpy as np
import torch
import torch.nn.functional as F
from torch import distributed, nn
from torch.utils import data

from .mixup import mixup_bce, mixup_two_targets

# adapted from https://github.com/valerystrizh/pytorch-histogram-loss
# adapted for multi-label classification


# # entropy minimization loss
# def loss_entropy(scores: torch.Tensor) -> torch.Tensor:
#     return -torch.mean(scores * torch.log(scores) + (1 - scores) * torch.log(1 - scores))


# # entropy minimization loss
# def log_loss_entropy(logits: torch.Tensor) -> torch.Tensor:
#     scores = logits.sigmoid()
#     return -torch.mean(torch.sum(scores * F.logsigmoid(logits) + (1 - scores) * F.logsigmoid(-logits), -1))


def update_co_entropy(
    base_co_entropy: float,
    cur_epoch: int,
    n_pu_epochs: int,
) -> float:
    co_entropy_w = (1 - math.cos((float(cur_epoch) / n_pu_epochs) * (math.pi / 2))) * base_co_entropy
    return co_entropy_w


class LabelDistributionLoss(torch.nn.Module):
    def __init__(
        self,
        priors: list[float],
        num_bins: int = 1,
        proxy: typing.Literal["polar"] = "polar",
        dist: typing.Literal["L1"] = "L1",
    ):
        super(LabelDistributionLoss, self).__init__()
        self.n_classes = len(priors)
        priors_array = np.array(priors)[:, np.newaxis]
        frac_priors = [1.0 / (2 * prior) for prior in priors]
        self.frac_priors: torch.Tensor
        self.register_buffer("frac_priors", torch.Tensor(frac_priors))

        self.step = 1 / num_bins  # bin width. predicted scores in [0, 1].
        # [0, 1+bin width)

        self.t: torch.Tensor
        self.register_buffer("t", torch.arange(0, 1 + self.step, self.step).view(1, -1))
        self.t_size = num_bins + 1

        if dist == "L1":
            self.dist = F.l1_loss
        else:
            raise NotImplementedError("The distance: {} is not defined!".format(dist))

        # proxy
        if proxy == "polar":
            proxy_p = np.zeros((self.n_classes, self.t_size), dtype=float)
            proxy_n = np.zeros_like(proxy_p)
            proxy_p[:, -1] = 1
            proxy_n[:, 0] = 1
        else:
            raise NotImplementedError("The proxy: {} is not defined!".format(proxy))

        proxy_mix = priors_array * proxy_p + (1 - priors_array) * proxy_n

        # to torch tensor
        self.proxy_p: torch.Tensor
        self.proxy_mix: torch.Tensor
        self.register_buffer("proxy_p", torch.Tensor(proxy_p))
        self.register_buffer("proxy_mix", torch.Tensor(proxy_mix))

    def histogram(self, scores: torch.Tensor) -> torch.Tensor:
        scores_rep = scores.repeat(1, self.t_size)

        hist = torch.abs(scores_rep - self.t)

        inds = hist > self.step
        hist = self.step - hist  # switch values
        hist[inds] = 0

        return hist.sum(dim=0) / (len(scores) * self.step)

    def forward(self, logits: torch.Tensor, ys: torch.Tensor) -> torch.Tensor:
        outputs = torch.sigmoid(logits)

        loss = torch.scalar_tensor(0, device=logits.device)
        for c in range(self.n_classes):
            scores = outputs[:, c]
            labels = ys[:, c]
            labels = labels.view(-1, 1)

            scores = scores.view_as(labels)
            s_p = scores[labels == 1].view(-1, 1)
            s_u = scores[labels == 0].view(-1, 1)

            l_p = 0
            l_u = 0
            if s_p.numel() > 0:
                hist_p = self.histogram(s_p)
                l_p = self.dist(hist_p, self.proxy_p[c], reduction="mean")
            if s_u.numel() > 0:
                hist_u = self.histogram(s_u)
                l_u = self.dist(hist_u, self.proxy_mix[c], reduction="mean")

            loss_c = l_p + self.frac_priors[c] * l_u
            loss += loss_c

        return loss


class DistPULoss(torch.nn.Module):
    def __init__(
        self,
        priors: list[float],
        warmup_mu: float,
        base_co_entropy: float,
        mixup_entropy: float,
        mixup_mu: float,
        num_bins: int = 1,
        proxy: typing.Literal["polar"] = "polar",
        dist: typing.Literal["L1"] = "L1",
    ):
        super(DistPULoss, self).__init__()
        self.ldl = LabelDistributionLoss(priors, num_bins, proxy, dist)
        self.warmup_mu = warmup_mu
        self.mixup_entropy = mixup_entropy
        self.mixup_mu = mixup_mu
        self.base_co_entropy = self.co_entropy = base_co_entropy

    def update_co_entropy(
        self,
        cur_epoch: int,
        n_pu_epochs: int,
    ) -> None:
        self.co_entropy_w = (1 - math.cos((float(cur_epoch) / n_pu_epochs) * (math.pi / 2))) * self.base_co_entropy

    def forward(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        mixup_data: tuple[torch.Tensor, torch.Tensor, torch.Tensor, float] | None,
    ) -> torch.Tensor:
        # Warmup stage
        loss = self.ldl(logits, target)

        mask = target != 1
        # compute the average for each class over the batch dim
        denominator = mask.sum(dim=0, keepdim=True).repeat(mask.size(0), 1)
        entropy = (
            F.binary_cross_entropy_with_logits(
                logits[mask],
                logits[mask].sigmoid(),
                reduction="none",
            )
            / denominator[mask]
        ).sum()
        loss += self.warmup_mu * entropy

        if mixup_data is None:
            return loss

        # Second stage
        logits_mixup, y_a, y_b, lam = mixup_data

        mix_entropy = (
            F.binary_cross_entropy_with_logits(
                logits_mixup,
                logits_mixup.sigmoid(),
                reduction="none",
            )
            .sum(dim=-1)
            .mean()
        )
        mix_bce = mixup_bce(logits_mixup, y_a, y_b, lam, reduction="none").sum(dim=-1).mean()
        return loss + self.co_entropy * entropy + self.mixup_entropy * mix_entropy + self.mixup_mu * mix_bce


def forward(
    model: nn.Module,
    batch: dict[str, torch.Tensor],
    pseudo_labels: torch.Tensor,
    current_epoch: int,
    dup_warmup_length: int,
    mixup_alpha: float,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor, float] | None]:
    logits = torch.clamp(model(batch["image"]), min=-10, max=8)

    if current_epoch < dup_warmup_length:
        return logits, None

    pseudos = pseudo_labels[batch["id"]]
    pseudos[batch["singlelabel"] == 1] = 1
    pseudo_labels[batch["id"]] = logits.detach().sigmoid().float() # For AMP that use float16 vs pseudolabels in float32s

    # mixup
    mixed_x, y_a, y_b, lam = mixup_two_targets(batch["image"], pseudos, mixup_alpha)

    logits_mixup = torch.clamp(model(mixed_x), min=-10, max=8)

    return logits, (logits_mixup, y_a, y_b, lam)


def on_train_epoch_start(
    train_dataloader: data.DataLoader,
    loss_module: DistPULoss,
    current_epoch: int,
    max_epochs: int,
    dup_warmup_length: int,
    epoch_pseudo_labels: torch.Tensor,
    pseudo_labels: torch.Tensor,
    model: nn.Module,
):
    logger = logging.getLogger("spml_sota.dist_pu.on_train_epoch_start")
    # 1. update pseudo labels
    if current_epoch == dup_warmup_length:
        logger.info(f"Start the 2nd stage of Dist-PU at epoch {current_epoch}.")
        epoch_pseudo_labels.fill_(0)
        with torch.inference_mode():
            for batch in train_dataloader:
                imgs, ids = (
                    batch["image"].to(epoch_pseudo_labels.device),
                    batch["id"].to(epoch_pseudo_labels.device),
                )

                # forward pass
                logits = model(imgs)
                scores = torch.sigmoid(logits)
                epoch_pseudo_labels[ids] = scores.detach()
        if distributed.is_initialized() and distributed.get_world_size() > 1:
            distributed.all_reduce(epoch_pseudo_labels, distributed.ReduceOp.SUM)

    # 2. update co-entropy weight
    if current_epoch >= dup_warmup_length:
        pseudo_labels[:] = epoch_pseudo_labels.clone()
        loss_module.update_co_entropy(
            current_epoch,
            max_epochs - dup_warmup_length,
        )


def on_train_epoch_end(
    current_epoch: int,
    dup_warmup_length: int,
    epoch_pseudo_labels: torch.Tensor,
    pseudo_labels: torch.Tensor,
):
    if current_epoch >= dup_warmup_length:
        if distributed.is_initialized() and distributed.get_world_size() > 1:
            distributed.all_reduce(epoch_pseudo_labels, distributed.ReduceOp.SUM)
            epoch_pseudo_labels -= pseudo_labels * (distributed.get_world_size() - 1)
