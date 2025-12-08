import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ELR_loss(nn.Module):
    def __init__(
        self,
        num_examp: int,
        num_classes: int = 10,
        elr_beta: float = 0.3,
        elr_lambda: float = 0.5,
    ):
        super(ELR_loss, self).__init__()
        self.num_classes = num_classes
        self._lambda = elr_lambda
        self.beta = elr_beta
        self.labels: torch.Tensor

        self.register_buffer("labels", torch.zeros(num_examp, self.num_classes, dtype=torch.float))

    def forward(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # y_pred = F.softmax(output, dim=1)
        y_pred = F.sigmoid(logits)
        # y_pred = torch.clamp(y_pred, 1e-4, 1.0 - 1e-4)
        y_pred = y_pred + (y_pred < 0.5) * 1e-4 - (y_pred >= 0.5) * 1e-4
        y_pred_ = y_pred.detach()
        # print(f"{self.labels.shape=}, {ids.max()=}")
        self.labels[ids] = self.beta * self.labels[ids] + (1 - self.beta) * (
            (y_pred_)  # / (y_pred_).sum(dim=1, keepdim=True)
        )

        bce_loss = F.binary_cross_entropy_with_logits(logits, target.float())
        # elr_reg = ((1 - (self.target[index] * y_pred).sum(dim=1)).log()).mean()

        # keep_ids = (self.labels[ids] > 0.1) + (target!=1)
        # keep_ids = (target != 1)
        # elr_reg = (1 - (self.labels[ids][keep_ids] * y_pred[keep_ids])).log().mean()

        elr_reg = (1 - (self.labels[ids] * y_pred)).log().mean()
        # ==================================================================================================
        #         # # # # # label-wise modification
        #         # threshold = 0.1
        #         # labels_ = self.labels[ids]
        #         # labels_[target == 1] = 1
        #         # pos_ids = labels_ > threshold
        #         # labels_ = 0.5 + 0.5 * (labels_-threshold)/(1-threshold)
        #         # labels_ = labels_[pos_ids][:,None]
        #         # labels_ = torch.cat((labels_, 1 - labels_), dim=1)
        #         # # y_pred_ = y_pred[:,None]
        #         # y_pred_ = y_pred[pos_ids][:,None]
        #         # y_pred_ = torch.cat((y_pred_, 1 - y_pred_), dim=1)
        #         # elr_reg = (1 - (labels_ * y_pred_).sum(dim=1)).log().mean() # .log().mean()
        #         # # # # label-wise modification
        # ==================================================================================================
        final_loss = bce_loss + self._lambda * elr_reg
        # return bce_loss
        return final_loss, bce_loss, elr_reg


class Adaptive_ELR_loss(nn.Module):
    def __init__(
        self,
        num_examp: int,
        num_classes: int = 10,
        elr_beta: float = 0.3,
        elr_lambda: float = 0.5,
        elr_gamma: float = 0.5,
        elr_remove_positive: bool = True,
        elr_adaptive_lambda: bool = False,
        elr_adaptive_sigmoidc: float = 5.0,
        elr_lambda_min: float = 1.0,
        elr_adaptive_beta: bool = False,
        elr_beta_max: float = 1.0,
        elr_use_student_ema_labels: bool = True,
    ):
        super(Adaptive_ELR_loss, self).__init__()
        self.num_classes = num_classes
        self._lambda = elr_lambda
        self.adaptive_lambda = elr_adaptive_lambda
        self.sigmoidc = elr_adaptive_sigmoidc
        self.lambda_min = elr_lambda_min
        self.beta = elr_beta
        self.gamma = elr_gamma
        self.adaptive_beta = elr_adaptive_beta
        self.beta_max = elr_beta_max
        self.remove_positive = elr_remove_positive
        self.use_student_ema_labels = elr_use_student_ema_labels
        self.labels: torch.Tensor
        self.register_buffer("labels", torch.zeros(num_examp, self.num_classes, dtype=torch.float))

    def forward(
        self,
        logits: torch.Tensor,
        logits_tea: torch.Tensor,
        ids: torch.Tensor,
        target: torch.Tensor,
        student_predicts: torch.Tensor,
        trigger: bool = False,
        mixup_lambda: float = 1,
        mixup_index: torch.Tensor | None = None,
        epoch_index: list[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bce_loss = F.binary_cross_entropy_with_logits(logits, target.float())

        if trigger:
            # # student predictions for calculating ELR
            y_pred = F.sigmoid(logits)  # mixup predictions
            y_pred = y_pred + (y_pred < 0.5) * 1e-4 - (y_pred >= 0.5) * 1e-4
            # # # teacher regularization
            y_pred_tea = F.sigmoid(logits_tea)
            y_pred_tea = y_pred_tea + (y_pred_tea < 0.5) * 1e-4 - (y_pred_tea >= 0.5) * 1e-4
            y_pred_tea_ = y_pred_tea.detach()
            # # # # # # original taking teacher predcionts from no-mixup input
            if self.use_student_ema_labels:
                y_pseudo_org = self.gamma * y_pred_tea_ + (1 - self.gamma) * self.labels[ids]
            else:
                y_pred_ = student_predicts + (student_predicts < 0.5) * 1e-4 - (student_predicts >= 0.5) * 1e-4
                y_pseudo_org = self.gamma * y_pred_tea_ + (1 - self.gamma) * y_pred_
            if mixup_lambda < 1:
                y_pseudo = mixup_lambda * y_pseudo_org + (1 - mixup_lambda) * y_pseudo_org[mixup_index]
            else:
                y_pseudo = y_pseudo_org

            # ELR
            if self.remove_positive:
                elr_reg = ((1 - (y_pseudo * y_pred)).log() * (1 - target)).sum() / (1 - target).sum()
            else:
                elr_reg = (1 - (y_pseudo * y_pred)).log().mean()

            # final loss
            if self.adaptive_lambda:
                scale = self._sigmoid_rampdown(epoch_index[1]-epoch_index[0], epoch_index[2]-epoch_index[0])
                lambda_ = self.lambda_min + (self._lambda-self.lambda_min)*scale
            else:
                lambda_ = self._lambda
            final_loss = bce_loss + lambda_ * elr_reg
        else:
            final_loss = bce_loss
            elr_reg = torch.scalar_tensor(0, device=logits.device)
            y_pseudo_org = None

        # smoothed student predictions as pseudo labels
        y_pred_ = student_predicts + (student_predicts < 0.5) * 1e-4 - (student_predicts >= 0.5) * 1e-4
        y_pred_ = y_pred_.detach()
        if self.adaptive_beta and trigger:
            scale = self._sigmoid_rampdown(epoch_index[1]-epoch_index[0], epoch_index[2]-epoch_index[0])
            beta = self.beta + (self.beta_max-self.beta)*(1-scale)
        else:
            beta = self.beta
        self.labels[ids] = beta * self.labels[ids] + (1 - beta) * y_pred_

        return final_loss, bce_loss, elr_reg, y_pseudo_org
    
    def _sigmoid_rampdown(self, current, rampup_length):
        """Exponential rampup from https://arxiv.org/abs/1610.02242"""
        if rampup_length == 0:
            return 1.0
        else:
            current = np.clip(current, 0.0, rampup_length)
            phase = 1.0 - current / rampup_length
            return 1-np.exp(-self.sigmoidc * phase * phase)


class Adaptive_ELR_loss_w_hard_correct(nn.Module):
    def __init__(
        self,
        num_examp: int,
        num_classes: int = 10,
        elr_beta: float = 0.3,
        elr_lambda: float = 0.5,
        elr_gamma: float = 0.5,
        negative_threshold: float = 0.3,
    ):
        super(Adaptive_ELR_loss_w_hard_correct, self).__init__()
        self.num_classes = num_classes
        self._lambda = elr_lambda
        self.beta = elr_beta
        self.gamma = elr_gamma
        self.negative_threshold = negative_threshold
        self.labels: torch.Tensor

        self.register_buffer("labels", torch.zeros(num_examp, self.num_classes, dtype=torch.float))

    def forward(
        self,
        logits: torch.Tensor,
        logits_tea: torch.Tensor,
        ids: torch.Tensor,
        target: torch.Tensor,
        student_predicts: torch.Tensor,
        trigger: bool = False,
        mixup_lambda: float = 1,
        mixup_index: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if trigger:
            # hard correction
            y_pred_tea = F.sigmoid(logits_tea)
            y_pred_tea = y_pred_tea + (y_pred_tea < 0.5) * 1e-4 - (y_pred_tea >= 0.5) * 1e-4
            y_pred_tea_ = y_pred_tea.detach()
            y_pesudo = self.gamma * y_pred_tea_ + (1 - self.gamma) * self.labels[ids]
            target[y_pesudo > 0.5] = 1
            select_mask = (target == 1) + (y_pesudo < self.negative_threshold)
            select_mask = select_mask.float()

            # mixup
            if mixup_lambda < 1:
                target = mixup_lambda * target + (1 - mixup_lambda) * target[mixup_index]
                select_mask = mixup_lambda * select_mask + (1 - mixup_lambda) * select_mask[mixup_index]

            # bce
            bce_loss = F.binary_cross_entropy_with_logits(logits, target.float(), reduction="none")
            bce_loss = (bce_loss * select_mask).sum() / select_mask.sum()

            # elr
            y_pred = F.sigmoid(logits)
            y_pred = y_pred + (y_pred < 0.5) * 1e-4 - (y_pred >= 0.5) * 1e-4
            if mixup_lambda < 1:
                y_pesudo = mixup_lambda * y_pesudo + (1 - mixup_lambda) * y_pesudo[mixup_index]
            elr_reg = ((1 - (y_pesudo * y_pred)).log() * (1 - select_mask)).sum() / (1 - select_mask).sum()
        else:
            # bce
            bce_loss = F.binary_cross_entropy_with_logits(logits, target.float())
            elr_reg = torch.scalar_tensor(0, device=logits.device)

        final_loss = bce_loss + self._lambda * elr_reg

        # smoothed student predictions as pseudo labels
        y_pred_ = student_predicts + (student_predicts < 0.5) * 1e-4 - (student_predicts >= 0.5) * 1e-4
        # y_pred_ = y_pred.detach()
        self.labels[ids] = self.beta * self.labels[ids] + (1 - self.beta) * y_pred_

        return final_loss, bce_loss, elr_reg


class Adaptive_ELR_plus_loss(nn.Module):
    def __init__(
        self,
        num_examp: int,
        num_classes: int = 10,
        elr_beta: float = 0.3,
        elr_lambda: float = 0.5,
        elr_gamma: float = 0.5,
        elr_remove_positive: bool = True,
    ):
        super(Adaptive_ELR_plus_loss, self).__init__()
        self.num_classes = num_classes
        self._lambda = elr_lambda
        self.beta = elr_beta
        self.gamma = elr_gamma
        self.remove_positive = elr_remove_positive
        # self.labels1: torch.Tensor
        # self.labels2: torch.Tensor

        self.register_buffer("labels1", torch.zeros(num_examp, self.num_classes, dtype=torch.float))
        self.register_buffer("labels2", torch.zeros(num_examp, self.num_classes, dtype=torch.float))

    def forward(
        self,
        model_index: int,
        logits: torch.Tensor,
        logits_tea: torch.Tensor,
        ids: torch.Tensor,
        target: torch.Tensor,
        student_predicts: torch.Tensor,
        trigger: bool = False,
        mixup_lambda: float = 1,
        mixup_index: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert model_index in [1, 2], "model_index should be 1 or 2"
        bce_loss = F.binary_cross_entropy_with_logits(logits, target.float())

        if trigger:
            # student predictions for calculating ELR
            y_pred = F.sigmoid(logits)
            y_pred = y_pred + (y_pred < 0.5) * 1e-4 - (y_pred >= 0.5) * 1e-4
            # # # teacher regularization
            y_pred_tea = F.sigmoid(logits_tea)
            y_pred_tea = y_pred_tea + (y_pred_tea < 0.5) * 1e-4 - (y_pred_tea >= 0.5) * 1e-4
            y_pred_tea_ = y_pred_tea.detach()
            if model_index == 1:
                labels = self.labels2[ids]
            else:
                labels = self.labels1[ids]
            y_pesudo = self.gamma * y_pred_tea_ + (1 - self.gamma) * labels
            if mixup_lambda < 1:
                y_pesudo = mixup_lambda * y_pesudo + (1 - mixup_lambda) * y_pesudo[mixup_index]
            # ELR
            if self.remove_positive:
                elr_reg = ((1 - (y_pesudo * y_pred)).log() * (1 - target)).sum() / (1 - target).sum()
            else:
                elr_reg = (1 - (y_pesudo * y_pred)).log().mean()

            # final loss
            final_loss = bce_loss + self._lambda * elr_reg
        else:
            final_loss = bce_loss
            elr_reg = torch.scalar_tensor(0, device=logits.device)

        # update student pseudo labels
        y_pred_ = student_predicts + (student_predicts < 0.5) * 1e-4 - (student_predicts >= 0.5) * 1e-4
        y_pred_ = y_pred_.detach()
        if model_index == 1:
            self.labels1[ids] = self.beta * self.labels1[ids] + (1 - self.beta) * y_pred_
        else:
            self.labels2[ids] = self.beta * self.labels2[ids] + (1 - self.beta) * y_pred_

        return final_loss, bce_loss, elr_reg
