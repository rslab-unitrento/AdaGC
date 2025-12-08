"""
PyTorch port of the RCML loss utilities (original TensorFlow implementation by
Ahmet Kerem Aksoy). This module provides:

- groupLasso: identify potentially noisy classes per sample and per-sample error
  scores using the Group Lasso heuristic
- calculate_loss: dispatcher for BCE / Focal / SAT / ELR style losses
- ELR / SelfAdaptiveTrainingCE minimal compatible classes
- mmd / faster_mmd: MMD implementations used for L2/L3 divergence terms
- l2l3_loss: wrapper returning L2, L3 (or zeros)
- loss_fun: main function translated from TensorFlow -> PyTorch

The API mirrors the original code so it can be used as a drop-in replacement
in training scripts that expect the same return values.
"""

from __future__ import annotations

import math
from typing import Tuple, Dict, Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import torch
import torch.nn as nn


class SwapRateCalculator:
    def __init__(self, start, end, epochs):
        self.start = start
        self.end = end
        self.epochs = epochs
        self.static_epoch_perc = 0.1 # For the last 10% of epochs, rate is set to 1.
        self.static_epochs = [self.epochs-epoch for epoch in range(int(self.epochs * self.static_epoch_perc))]
        self.swap_gap = self.end - self.start
        self.dynamic_epochs = self.epochs - len(self.static_epochs)

    def calculate_swap_rate(self, epoch):
        '''
        Returns the swap rate being between start and end
        '''
        if epoch in self.static_epochs:
            return self.end / 100

        # epoch-1 because epochs start with 1 in run_together.py
        return int(self.start + ((epoch-1) * (self.swap_gap / self.epochs))) / 100


class MultiOutputResNet(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.features = None
        
        # register hook to get the output of the third block
        self._register_hook()
    
    def _register_hook(self):
        """Register hook to capture the output of the third block"""
        def hook_fn(module, input, output):
            self.features = output
            
        # Identify the third block based on ResNet structure
        # ResNet blocks are usually stored in: layer1, layer2, layer3, layer4
        if hasattr(self.model, 'layer3'):
            # Standard ResNet structure
            target_layer = self.model.layer3
        elif hasattr(self.model, 'stages'):
            # Some variants may use stages
            target_layer = self.model.stages[2]
        else:
            # Try other common attribute names
            for name, module in self.model.named_children():
                if name in ['block3', 'stage3', 'layer3']:
                    target_layer = module
                    break
            else:
                raise AttributeError("Can't find the thirdblock")
        
        target_layer.register_forward_hook(hook_fn)
    
    def forward(self, x):
        output = self.model(x)
        return output, self.features


class RCMLLoss(nn.Module):
    def __init__(self,
                 miss_alpha: float,
                 extra_beta: float,
                 lambda2: float,
                 lambda3: float,
                 sigma: float):
        super(RCMLLoss, self).__init__()
        self.miss_alpha = miss_alpha
        self.extra_beta = extra_beta
        self.lambda2 = lambda2
        self.lambda3 = lambda3
        self.sigma = sigma

    def forward(self,
                y: torch.Tensor,
                swap_rate: float,
                logits: Dict[str, torch.Tensor],) -> Tuple[Dict[str, Any], float, float, Dict[str, Any], Any, Dict[str, Any], Dict[str, Any]]:
        return self._loss_fun(y, swap_rate, logits)
    
    def _loss_fun(self, y: torch.Tensor, swap_rate: float, logits: Dict[str, torch.Tensor]):
        """
        PyTorch port of the TF loss_fun. Returns the same structure as the TF version.

        Args:
            y: (B, C) binary labels (torch.float or int)
            swap_rate: fraction in [0,1]
            logits: dict containing keys 'logits_1', optionally 'logits_2', 'l2_logits_m1', 'l2_logits_m2'
            epoch: current epoch (int)
            batch_size: batch size (int)
            args: object with attributes used by calculate_loss, groupLasso, l2l3_loss, etc.

        Returns: same tuple as original TF function
        """
        probabilities_1 = torch.sigmoid(logits["logits_1"])  # (B, C)
        error_loss_array_1 = self._groupLasso(y, probabilities_1, self.miss_alpha, self.extra_beta)
        error_loss_array_1 = error_loss_array_1.detach()
        loss_array_1 = self._calculate_loss(y, logits["logits_1"])

        probabilities_2 = torch.sigmoid(logits["logits_2"])  # (B, C)
        error_loss_array_2 = self._groupLasso(y, probabilities_2, self.miss_alpha, self.extra_beta)
        error_loss_array_2 = error_loss_array_2.detach()
        loss_array_2 = self._calculate_loss(y, logits["logits_2"])

        cutoff = int(y.numel() * swap_rate)

        # determine order low->high based on error array or random
        # if getattr(args, "random_instead_lasso", 0) == 1:
        #     low2high_error_args_1 = torch.randperm(int(batch_size), device=device)
        low2high_error_args_1 = torch.argsort(error_loss_array_1.reshape(-1))
        low_loss_args_1 = low2high_error_args_1[:cutoff]

        # if getattr(args, "random_instead_lasso", 0) == 1:
        #     low2high_error_args_2 = torch.randperm(int(batch_size), device=device)
        low2high_error_args_2 = torch.argsort(error_loss_array_2.reshape(-1))
        low_loss_args_2 = low2high_error_args_2[:cutoff]

        # peer network selects low-loss samples
        low_loss_samples_1 = torch.gather(loss_array_1.reshape(-1), 0, low_loss_args_2)
        low_loss_samples_2 = torch.gather(loss_array_2.reshape(-1), 0, low_loss_args_1)

        loss_1 = torch.mean(low_loss_samples_1)
        loss_2 = torch.mean(low_loss_samples_2)
        
        L2, L3 = self._l2l3_loss(
            divergence_metric="mmd",
            l2_logits_m1=logits["l2_logits_m1"],
            l2_logits_m2=logits["l2_logits_m2"],
            logits_1=logits["logits_1"],
            logits_2=logits["logits_2"],
        )

        return loss_1, loss_2, L2, L3
    

    @torch.no_grad()
    def _groupLasso(self, y: torch.Tensor, p: torch.Tensor, alpha: float, beta: float) -> torch.Tensor:
        """
        Group Lasso error for missing/extra class detection.

        Args:
            y: binary labels tensor shape (batch_size, num_classes) (0/1 float)
            p: probabilities tensor shape (batch_size, num_classes) (in [0,1])
            alpha: weight for missing-class error
            beta: weight for extra-class error

        Returns:
            losses: tensor of shape (batch_size,) with aggregated loss per sample
            classes: tensor of shape (batch_size,) with chosen class index (int64)
        """
        # ensure float
        y = y.float()
        p = p.float()

        # inverted labels
        inverted_y = 1.0 - y

        # select pairwise examples between 1 and 0 labels: shape (B, C_pos, C_neg) but we use broadcasting
        select_examples = (y.unsqueeze(1) * inverted_y.unsqueeze(2)).float()

        # pairwise difference k = 2*(p_j - p_i) + 1 clipped at 0
        k = p.unsqueeze(2) - p.unsqueeze(1)  # shape (B, C, C)
        k = 2.0 * k + 1.0
        k = torch.clamp(k, min=0.0)
        errors = k * k  # square

        # zero out 1-1, 0-0, and 0-1 pairs
        errors = errors * select_examples

        # loss_miss: sum over other classes (axis=2) then sqrt and sum over classes
        k_miss = torch.sum(errors, dim=2)  # shape (B, C)
        k_miss = k_miss + 1e-10
        groups_miss = torch.sqrt(k_miss)  # shape (B, C)
        # loss_miss = torch.sum(groups_miss, dim=1)  # shape (B,)

        # potential_missing = torch.argmax(groups_miss, dim=1)
        # missing_high = torch.max(groups_miss, dim=1).values

        # loss_extra: sum over classes (axis=1) then sqrt and sum over classes
        k_extra = torch.sum(errors, dim=1)  # shape (B, C)
        k_extra = k_extra + 1e-10
        groups_extra = torch.sqrt(k_extra)  # shape (B, C)
        # loss_extra = torch.sum(groups_extra, dim=1)  # shape (B,)

        # potential_extra = torch.argmax(groups_extra, dim=1)
        # extra_high = torch.max(groups_extra, dim=1).values

        # # choose missing or extra per sample
        # classes = torch.where(missing_high > extra_high, potential_missing, potential_extra).long()

        # losses = alpha * loss_miss + beta * loss_extra
        # return losses, classes
        losses = alpha * groups_miss + beta * groups_extra
        return losses
    

    def _bce_loss(self, y: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        """Return per-sample BCE loss (sum over classes).

        Args:
            y: (B, C)
            logits: (B, C)
        Returns:
            loss_array: (B,) tensor
        """
        loss = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
        return loss # torch.sum(loss, dim=1)


    def _focal_loss(self, y: torch.Tensor, logits: torch.Tensor, gamma: float = 2.0) -> torch.Tensor:
        """Sigmoid focal loss per sample (sum across classes).

        This approximates `tfa.losses.sigmoid_focal_crossentropy(..., from_logits=True)`.
        """
        probs = torch.sigmoid(logits)
        ce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
        p_t = probs * y + (1 - probs) * (1 - y)
        modulating_factor = (1.0 - p_t) ** gamma
        loss = modulating_factor * ce
        return torch.sum(loss, dim=1)


    def _calculate_loss(self, y: torch.Tensor, logits: torch.Tensor, loss_type: str="BCE") -> torch.Tensor:
        """Dispatcher that returns per-sample loss arrays (B,) similar to TF version.
        Expected `args.loss_fn` in {"FOCAL","BCE","SAT","ELR"}.
        """
        if loss_type == "FOCAL":
            return self._focal_loss(y, logits)
        else:
            return self._bce_loss(y, logits)


    def _normalize_matrix(self, matrix):
        """normalization"""
        epsilon = 1e-8  
        row_norms = torch.norm(matrix, dim=1, keepdim=True)
        row_norms = torch.clamp(row_norms, min=epsilon)  # avoid division by zero
        matrix_norm = matrix / row_norms
        return matrix_norm
        

    def _faster_mmd(self, X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        """Compute an RBF-kernel based MMD using matrix operations (PyTorch).

        X, Y: tensors shape (B, ...). We'll flatten per sample.
        """
        Xf = X.reshape(X.size(0), -1)
        Yf = Y.reshape(Y.size(0), -1)

        # normalization
        Xf = self._normalize_matrix(Xf)
        Yf = self._normalize_matrix(Yf)

        # matrix multiplications
        XX = torch.matmul(Xf, Xf.transpose(0, 1))
        XY = torch.matmul(Xf, Yf.transpose(0, 1))
        YY = torch.matmul(Yf, Yf.transpose(0, 1))

        # diagonal elements
        X_sqnorms = torch.diag(XX)
        Y_sqnorms = torch.diag(YY)

        def r(x):
            return x.unsqueeze(0)

        def c(x):
            return x.unsqueeze(1)

        K_XX = torch.exp(-(1.0 / self.sigma) * (-2.0 * XX + c(X_sqnorms) + r(X_sqnorms)))
        K_XY = torch.exp(-(1.0 / self.sigma) * (-2.0 * XY + c(X_sqnorms) + r(Y_sqnorms)))
        K_YY = torch.exp(-(1.0 / self.sigma) * (-2.0 * YY + c(Y_sqnorms) + r(Y_sqnorms)))

        return torch.mean(K_XX) - 2.0 * torch.mean(K_XY) + torch.mean(K_YY)


    def _l2l3_loss(self, divergence_metric: str,
                   l2_logits_m1: torch.Tensor,
                   l2_logits_m2: torch.Tensor,
                   logits_1: torch.Tensor,
                   logits_2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if divergence_metric == "mmd":
            L2 = self._faster_mmd(l2_logits_m1, l2_logits_m2) * self.lambda2
            L3 = self._faster_mmd(logits_1, logits_2) * self.lambda3
        elif divergence_metric == "nothing":
            L2 = torch.tensor(0.0)
            L3 = torch.tensor(0.0)
        else:
            # Unknown metric -> zero
            L2 = torch.tensor(0.0)
            L3 = torch.tensor(0.0)

        return L2, L3


if __name__ == "__main__":
    swapcal = SwapRateCalculator(100, 50, 70)
    for e in range(70):
        rate = swapcal.calculate_swap_rate(e+1)
        print(f"Epoch {e+1}: Swap Rate = {rate:.4f}")