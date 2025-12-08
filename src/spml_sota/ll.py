"""LL-(R/Ct/Cp) Losses as described in the paper Large Loss Matters in Weakly
Supervised Multi-Label Classification (CVPR 2022)
Code is adapted from the repo https://github.com/snucml/LargeLossMatters
"""

import math
import typing

import torch
from torch import distributed, nn
from torch.nn import functional as F

from ._utils import Matrix


def loss_an(
    logits: torch.Tensor, observed_labels: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:

    assert torch.min(observed_labels) >= 0
    # compute loss:
    loss_matrix = F.binary_cross_entropy_with_logits(
        logits, observed_labels, reduction="none"
    )
    corrected_loss_matrix = F.binary_cross_entropy_with_logits(
        logits, torch.logical_not(observed_labels).float(), reduction="none"
    )
    return loss_matrix, corrected_loss_matrix


class LLLoss(nn.Module):
    def __init__(
        self,
        mod_scheme: typing.Literal["LL-R", "LL-Ct", "LL-Cp"],
        delta_rel: float,
        observed_label_matrix: Matrix,
    ):
        super(LLLoss, self).__init__()

        if mod_scheme not in ["LL-R", "LL-Ct", "LL-Cp"]:
            raise NotImplementedError(
                'Only "LL-R", "LL-Ct", "LL-Cp" schemes are supported'
            )

        if not (0.1 <= delta_rel <= 0.5):
            print("delta_rel should be in range [0.1, 0.5] in original implementation")

        self.len_dataset, self.n_classes = observed_label_matrix.shape
        self.mod_scheme = mod_scheme
        self.clean_rate = 1
        self.delta_rel = delta_rel / 100

        self.observed_label_matrix: torch.Tensor
        self.register_buffer(
            "observed_label_matrix",
            torch.as_tensor(observed_label_matrix, dtype=torch.float),
        )
        if self.mod_scheme == "LL-Cp":
            self.epoch_label_matrix: torch.Tensor
            self.register_buffer(
                "epoch_label_matrix",
                torch.empty(observed_label_matrix.shape, dtype=torch.float),
            )

    def on_train_epoch_start(self) -> None:
        if self.mod_scheme == "LL-Cp":
            self.epoch_label_matrix = self.epoch_label_matrix.fill_(0)
        

    def forward(
        self, logits: torch.Tensor, target: torch.Tensor, ids: torch.Tensor
    ) -> torch.Tensor:
        batch_size, num_classes = logits.shape

        # unobserved_mask = target == 0
        unobserved_mask = self.observed_label_matrix[ids] == 0

        # compute loss for each image and class:
        # loss_matrix, corrected_loss_matrix = loss_an(logits, target)
        loss_matrix, corrected_loss_matrix = loss_an(
            logits, self.observed_label_matrix[ids]
        )

        if self.clean_rate == 1:  # if epoch is 1, do not modify losses
            loss = loss_matrix
        else:
            if self.mod_scheme == "LL-Cp":
                k = math.ceil(batch_size * num_classes * self.delta_rel)
            else:
                k = math.ceil(batch_size * num_classes * (1 - self.clean_rate))

            unobserved_loss = unobserved_mask * loss_matrix
            topk = torch.topk(unobserved_loss.flatten(), k)
            topk_lossvalue = topk.values[-1]
            if self.mod_scheme in ["LL-Ct", "LL-Cp"]:
                loss = torch.where(
                    unobserved_loss < topk_lossvalue, loss_matrix, corrected_loss_matrix
                )
            else:
                zero_loss_matrix = torch.zeros_like(loss_matrix)
                loss = torch.where(
                    unobserved_loss < topk_lossvalue, loss_matrix, zero_loss_matrix
                )

            if self.mod_scheme == "LL-Cp":
                correction_idx = torch.where(unobserved_loss > topk_lossvalue)
                self.epoch_label_matrix[
                    ids[correction_idx[0].cpu()], correction_idx[1].cpu()
                ] = 1

        return loss.mean()

    def on_train_epoch_end(self) -> None:
        self.clean_rate -= self.delta_rel
        if self.mod_scheme == "LL-Cp":
            if distributed.is_initialized() and distributed.get_world_size() > 1:
                distributed.all_reduce(self.epoch_label_matrix, distributed.ReduceOp.SUM)
            self.observed_label_matrix += self.epoch_label_matrix
            assert torch.all(self.observed_label_matrix < 2)