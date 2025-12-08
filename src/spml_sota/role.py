"""ROLE Losses as described in the paper Multi-Label Learning from Single
Positive Labels (CVPR 2021)
Code is adapted from the repo https://github.com/elijahcole/single-positive-multi-label
"""

import typing

import numpy as np
import torch
import torch.utils
from torch import nn
from torch.nn import functional as F

from ._utils import Matrix, Vector


def expected_positive_regularizer(
    preds: torch.Tensor,
    expected_num_pos: float,
    norm: typing.Literal["1", "2"] = "2",
) -> torch.Tensor:
    # Assumes predictions in [0,1].
    if norm == "1":
        return torch.abs(preds.sum(dim=1).mean(dim=0) - expected_num_pos)
    if norm == "2":
        return (preds.sum(dim=1).mean(dim=0) - expected_num_pos) ** 2
    raise NotImplementedError


def inverse_sigmoid(p: torch.Tensor | float) -> torch.Tensor:
    epsilon = 1e-9
    p = torch.clip(torch.as_tensor(p), min=epsilon, max=1 - epsilon)
    return torch.log(p / (1 - p))


class ANLoss(nn.BCEWithLogitsLoss):
    """Assume Negative"""

    def forward(
        self, logits: torch.Tensor, target: torch.Tensor, *args: torch.Tensor
    ) -> torch.Tensor:
        return super().forward(logits, target.float())


class IUNLoss(nn.Module):
    """A BCE loss where positive labels are the noisy single positives, while
    the negative labels are the true negatives from the oracle. This loss
    ignores the unknown positive labes (it acts as an ideal approach able to
    detect the true negative labels among the noisy negatives).
    """

    def forward(
        self, logits: torch.Tensor, target: torch.Tensor, oracle: torch.Tensor
    ) -> torch.Tensor:
        # y_pred -> B x C
        # y_true -> B x C
        # y_real -> B x C

        loss = torch.zeros_like(logits)
        loss[target == 1] = -F.logsigmoid(logits[target == 1])
        loss[oracle == 0] = -F.logsigmoid(-logits[oracle == 0])

        return loss.mean()


class ANLSLoss(nn.Module):
    """Assume Negative with Label Smoothing. label_smoothing can be customized
    for each class. Use a single-element list to use the same label_smoothing
    value for all classes. This works both for single-label and multi-label
    classification.
    """

    def __init__(
        self,
        label_smoothing: list[float] | Vector | torch.Tensor = [0.0],
        reduction: str = "mean",
    ):
        super(ANLSLoss, self).__init__()
        if not isinstance(label_smoothing, torch.Tensor):
            label_smoothing = torch.as_tensor(label_smoothing, dtype=torch.float32)

        if (label_smoothing <= 0).any() or (label_smoothing >= 1).any():
            raise ValueError(
                f"label_smoothing value must be between 0 and 1, not {label_smoothing}"
            )

        self.label_smoothing: torch.Tensor

        # Add batch dimension
        if label_smoothing.ndim == 1:
            label_smoothing = label_smoothing.unsqueeze(0)  # 1 x C
        self.register_buffer("label_smoothing", label_smoothing)
        self.reduction = reduction
        self.bce_with_logits = nn.BCEWithLogitsLoss(reduction=reduction)

    def forward(
        self, logits: torch.Tensor, target: torch.Tensor, *args: torch.Tensor
    ) -> torch.Tensor:
        target = (
            target * (1.0 - self.label_smoothing) + (1 - target) * self.label_smoothing
        )

        loss = self.bce_with_logits(logits, target)
        return loss


class WANLoss(nn.Module):
    """Weak Assume Negative loss, where the assumed negative are downweighted by
    a factor of gamma.
    """

    def __init__(
        self,
        gamma: float,
    ):
        super(WANLoss, self).__init__()

        if not (0 < gamma < 1):
            raise ValueError("gamma value must be between 0 and 1.")
        self.gamma = gamma

    def forward(
        self, logits: torch.Tensor, target: torch.Tensor, *args: torch.Tensor
    ) -> torch.Tensor:
        loss = torch.zeros_like(logits)
        # loss[target == 1] = -torch.log(logits[target == 1])
        loss[target == 1] = -F.logsigmoid(logits[target == 1])
        # loss[target == 0] = -self.gamma * torch.log(1.0 - logits[target == 0])
        loss[target == 0] = -self.gamma * F.logsigmoid(-logits[target == 0])
        return loss.mean()


class EPRLoss(nn.Module):
    """Expected Positive Regularization. Standard loss is computed only on
    positive labels, and, since no negative labels are used, regularization is
    performed by aligning the number of predicted labels with the expected
    number of positive labels.
    """

    def __init__(
        self,
        expected_num_pos: float,
    ):
        super(EPRLoss, self).__init__()

        if expected_num_pos <= 0:
            raise ValueError("expected_num_pos must be positive.")
        self.expected_num_pos = expected_num_pos

    def forward(
        self, logits: torch.Tensor, target: torch.Tensor, *args: torch.Tensor
    ) -> torch.Tensor:
        # positive_loss = -torch.log(logits[target == 1]).sum() / target.size(0)
        positive_loss = -F.logsigmoid(logits[target == 1]).sum() / target.size(0)

        reg_loss = expected_positive_regularizer(
            logits.sigmoid(), self.expected_num_pos, norm="2"
        ) / (target.size(1) ** 2)

        return positive_loss + reg_loss


class LabelEstimator(torch.nn.Module):
    def __init__(
        self, observed_label_matrix: Matrix, estimated_labels: Matrix | None = None
    ):
        super(LabelEstimator, self).__init__()

        # Note: observed_label_matrix is assumed to have values in {-1, 0, 1} indicating
        # observed negative, unknown, and observed positive labels, resp.

        num_examples, num_classes = observed_label_matrix.shape

        if estimated_labels is None:
            # initialize unobserved labels:
            w = 0.1
            q = inverse_sigmoid(0.5 + w)
            param_mtx = q * (2 * torch.rand(num_examples, num_classes) - 1)

            # initialize observed positive labels:
            init_logit_pos = inverse_sigmoid(0.995)
            idx_pos = torch.from_numpy((observed_label_matrix == 1).astype(np.bool_))
            param_mtx[idx_pos] = init_logit_pos
        else:
            param_mtx = inverse_sigmoid(torch.FloatTensor(estimated_labels))

        self.logits = torch.nn.Parameter(param_mtx)

    def forward(self, indices: torch.Tensor, *args: torch.Tensor) -> torch.Tensor:
        # This is a workaround to make the AMP to cast to half precision the logits,
        # if you simply index them it doesn't do it
        return F.one_hot(indices, self.logits.size(0)).float() @ self.logits


class ROLELoss(nn.Module):
    """Regularized online label estimation. This is like combining EPR with
    online estimated pseudo-labels and making it symmetric to supervise both
    the classifier and the pseudo label estimator.
    """

    def __init__(
        self,
        observed_label_matrix: Matrix,
        expected_num_pos: float,
    ):
        super(ROLELoss, self).__init__()
        self.len_dataset, self.n_classes = observed_label_matrix.shape
        self.g = LabelEstimator(observed_label_matrix)
        if expected_num_pos <= 0:
            raise ValueError("expected_num_pos must be positive.")
        self.expected_num_pos = expected_num_pos

    def forward(
        self, logits: torch.Tensor, target: torch.Tensor, ids: torch.Tensor
    ) -> torch.Tensor:
        estimated_label_logits: torch.Tensor = self.g(ids)

        estimated_labels = estimated_label_logits.sigmoid()
        estimated_labels_detached = estimated_label_logits.detach()
        preds = logits.sigmoid()
        preds_detached = logits.detach()

        # (image classifier) compute loss w.r.t. observed positives:
        loss_mtx_pos_1 = torch.zeros_like(logits)
        loss_mtx_pos_1[target == 1] = -F.logsigmoid(logits[target == 1])

        # (image classifier) compute loss w.r.t. label estimator outputs:
        loss_mtx_cross_1 = estimated_labels_detached * -F.logsigmoid(logits) + (
            1 - estimated_labels_detached
        ) * -F.logsigmoid(-logits)

        # (image classifier) compute regularizer:
        reg_1 = expected_positive_regularizer(
            preds, self.expected_num_pos, norm="2"
        ) / (self.n_classes**2)

        # (label estimator) compute loss w.r.t. observed positives:
        loss_mtx_pos_2 = torch.zeros_like(logits)
        loss_mtx_pos_2[target == 1] = -F.logsigmoid(estimated_label_logits[target == 1])

        # (label estimator) compute loss w.r.t. image classifier outputs:
        loss_mtx_cross_2 = preds_detached * -F.logsigmoid(estimated_label_logits) + (
            1.0 - preds_detached
        ) * -F.logsigmoid(-estimated_label_logits)

        # (label estimator) compute regularizer:
        reg_2 = expected_positive_regularizer(
            estimated_labels, self.expected_num_pos, norm="2"
        ) / (self.n_classes**2)

        # compute final loss matrix:
        reg_loss = 0.5 * (reg_1 + reg_2)
        loss_mtx = 0.5 * (loss_mtx_pos_1 + loss_mtx_pos_2)
        loss_mtx += 0.5 * (loss_mtx_cross_1 + loss_mtx_cross_2)

        return loss_mtx.mean() + reg_loss
