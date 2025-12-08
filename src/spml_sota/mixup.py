import typing
import numpy as np
import torch
from torch.nn import functional as F


# adapted from https://github.com/iBelieveCJM/Tricks-of-Semi-supervisedDeepLeanring-Pytorch
def mixup_two_targets(
    x: torch.Tensor,
    y: torch.Tensor,
    alpha: float = 1.0,
    is_bias: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """
    Returns mixed inputs, pairs of targets, and lambda
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0
    if is_bias:
        lam = max(lam, 1.0 - lam)

    indices = torch.randperm(x.size(0)).to(x.device)

    mixed_x = lam * x + (1 - lam) * x[indices, :]
    y_a, y_b = y, y[indices]
    return mixed_x, y_a, y_b, lam


def mixup_data_xy(
    x: torch.Tensor,
    y: torch.Tensor,
    alpha: float = 1.0,
    is_bias: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, float, torch.Tensor]:
    """
    Returns mixed inputs, mixed targets, lambda, and indices
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    if is_bias:
        lam = max(lam, 1 - lam)

    indices = torch.randperm(x.size(0)).to(x.device)

    mixed_x = lam * x + (1 - lam) * x[indices, :]
    mixed_y = lam * y + (1 - lam) * y[indices]

    return mixed_x, mixed_y, lam, indices


def mixup_bce(
    logits: torch.Tensor,
    targets_a: torch.Tensor,
    targets_b: torch.Tensor,
    lam: float,
    reduction: typing.Literal["none", "mean", "sum"] = "mean",
) -> torch.Tensor:
    mixup_loss_a = F.binary_cross_entropy_with_logits(logits, targets_a, reduction=reduction)
    mixup_loss_b = F.binary_cross_entropy_with_logits(logits, targets_b, reduction=reduction)

    mixup_loss = lam * mixup_loss_a + (1 - lam) * mixup_loss_b
    return mixup_loss


# NOTE: Unused
# def mixup_ce_loss_with_softmax(
#     preds: torch.Tensor,
#     targets_a: torch.Tensor,
#     targets_b: torch.Tensor,
#     lam: float,
# ) -> torch.Tensor:
#     """
#     mixed categorical cross-entropy loss
#     """
#     mixup_loss_a = -torch.mean(
#         torch.sum(F.softmax(targets_a, 1) * F.log_softmax(preds, dim=1), dim=1)
#     )
#     mixup_loss_b = -torch.mean(
#         torch.sum(F.softmax(targets_b, 1) * F.log_softmax(preds, dim=1), dim=1)
#     )

#     mixup_loss = lam * mixup_loss_a + (1 - lam) * mixup_loss_b
#     return mixup_loss

# NOTE: device is not an argument of mixup_two_targets, unused function BTW so no harm
# def get_mix_up_loss(x, y, model, device):
#     mixed_x, y_a, y_b, lam = mixup_two_targets(
#         x, y, alpha=1.0, device=device, is_bias=False
#     )
#     return mixup_ce_loss_with_softmax(model(mixed_x), y_a, y_b, lam)


# NOTE: Unused
# def balancemix_data_xy(x, y, pos_probs, neg_probs, alpha=1.0, is_bias=True):
#     """
#     Returns mixed inputs, pairs of targets, and lambda
#     """
#     if alpha > 0:
#         lam = np.random.beta(alpha, alpha)
#     else:
#         lam = 1
#     if is_bias:
#         lam = max(lam, 1 - lam)

#     pos_probs = pos_probs.view(1, -1)
#     neg_probs = neg_probs.view(1, -1)
#     scores = y * pos_probs + (1 - y) * neg_probs
#     scores = scores.sum(dim=1)

#     scores = (1 / scores) / (1 / scores).sum()
#     index = torch.argmax(scores)

#     mixed_x = lam * x + (1 - lam) * x[index, :]
#     mixed_y = lam * y + (1 - lam) * y[index]

#     return mixed_x, mixed_y, lam, index


# NOTE: Unused
# def balancemix_data_xy_multiple(x, y, pos_probs, neg_probs, alpha=1.0, is_bias=True):
#     """
#     Returns mixed inputs, pairs of targets, and lambda
#     """
#     if alpha > 0:
#         lam = np.random.beta(alpha, alpha)
#     else:
#         lam = 1
#     if is_bias:
#         lam = max(lam, 1 - lam)

#     pos_probs = pos_probs.view(1, -1)
#     neg_probs = neg_probs.view(1, -1)
#     scores = y * pos_probs + (1 - y) * neg_probs
#     scores = scores.sum(dim=1)

#     scores = (1 / scores) / (1 / scores).sum()
#     # index = torch.argmax(scores)
#     indexes = torch.multinomial(scores, num_samples=y.shape[0], replacement=True)
#     indexes.to(x.device)

#     mixed_x = lam * x + (1 - lam) * x[indexes, :]
#     mixed_y = lam * y + (1 - lam) * y[indexes]

#     return mixed_x, mixed_y, lam, indexes
