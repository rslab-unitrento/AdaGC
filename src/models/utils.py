"""
Utility functions for constructing models

@author: Liu, Chenying
"""

import copy
import math
import os
import typing

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import _LRScheduler


class GenerativeLinear(nn.Module):
    def __init__(
        self,
        dim: int,
        n_classes: int,
        use_norm: bool = True,
        temperature: float = 1.0,  # 0.05,
        **kwargs,
    ):
        super(GenerativeLinear, self).__init__()
        self.class_prototypes = nn.Parameter(torch.Tensor(n_classes, dim))
        stdv = 1.0 / math.sqrt(self.class_prototypes.size(1))
        self.class_prototypes.data.uniform_(-stdv, stdv)
        self.use_norm = use_norm

        self.temperature = temperature

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_norm:
            norm_cls_protos = F.normalize(self.class_prototypes, dim=1)
        else:
            norm_cls_protos = self.class_prototypes
        logits = F.linear(x, norm_cls_protos)
        logits /= self.temperature

        return logits


# # # # # model with separate feature extractor and header # # # # #
class ResModel(torch.nn.Module):
    def __init__(
        self,
        model: nn.Module,
        freeze_feature_extractor: bool = False,
        use_norm_in_header: bool = True,
        temperature: float = 1.0,
    ):
        super(ResModel, self).__init__()

        feature_extractor = torch.nn.Sequential(*list(model.children())[:-2])
        nc, dim = list(model.children())[-1].weight.shape
        # header = torch.nn.Sequential(*list(model.children())[-2:])  # SelectAdaptivePool2d, Linear
        header = nn.Sequential(
            list(model.children())[-2],
            GenerativeLinear(
                dim=dim,
                n_classes=nc,
                use_norm=use_norm_in_header,
                temperature=temperature,
            ),
        )

        if freeze_feature_extractor:
            for param in feature_extractor.parameters():
                param.requires_grad = False

        self.feature_extractor = feature_extractor
        self.header = header

    def unfreeze_feature_extractor(self) -> None:
        for param in self.feature_extractor.parameters():
            param.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.header(self.feature_extractor(x))


class ConditionalExponentialScheduler(_LRScheduler):
    def __init__(self, optimizer, gamma=0.9, last_epoch=-1):
        """
        Exponential LR scheduler that only starts decaying when condition is met.
        
        Args:
            optimizer: Wrapped optimizer
            gamma: Multiplicative factor of learning rate decay
            last_epoch: The index of last epoch
        """
        self.gamma = gamma
        self.condition_met = False
        super().__init__(optimizer, last_epoch)
        
    def get_lr(self):
        if not self.condition_met:
            # Return base learning rates when condition not met
            return [group['lr'] for group in self.optimizer.param_groups]
        # Apply exponential decay when condition is met
        return [group['lr'] * self.gamma for group in self.optimizer.param_groups]
    
    def trigger_condition(self):
        """Manually trigger the exponential decay"""
        self.condition_met = True


class ConditionalCosineScheduler(_LRScheduler):
    def __init__(self, optimizer, final_lr, final_epoch=-1, trigger_epoch=None, last_epoch=-1):
        """
        Cosine LR scheduler that starts decaying only after a trigger epoch.
        
        Args:
            optimizer: Wrapped optimizer
            final_lr: Final learning rate after decay (absolute value, not ratio)
            trigger_epoch: Epoch at which to start decay (None = manual trigger)
            last_epoch: The index of last epoch
        """
        self.final_lr = final_lr
        self.trigger_epoch = trigger_epoch
        self.final_epoch = final_epoch
        self.condition_met = trigger_epoch is not None
        self.starting_lrs = [group['lr'] for group in optimizer.param_groups]
        super().__init__(optimizer, last_epoch)
        
    def get_lr(self):
        if not self.condition_met:
            return [group['lr'] for group in self.optimizer.param_groups]
            
        # Calculate progress since trigger (0-1 range) - scheduler.last_epoch: Current epoch index
        progress = (self.last_epoch - self.trigger_epoch) / (self.final_epoch - self.trigger_epoch)
        progress = min(progress, 1.0)  # Clamp to 1.0 if we exceed max_epochs
        
        return [
            self.final_lr + 0.5 * (initial_lr - self.final_lr) * 
            (1 + math.cos(math.pi * progress))
            for initial_lr in self.starting_lrs
        ]
    
    def trigger_condition(self):
        """Manually trigger the cosine decay"""
        assert not self.condition_met, "Condition already met, cannot trigger again"
        self.condition_met = True
        self.trigger_epoch = self.last_epoch
        if self.final_epoch == -1:
            self.final_epoch = self.last_epoch + self._max_epochs
    
    @property
    def _max_epochs(self):
        """Heuristic for default max epochs (can be overridden)"""
        return self.trigger_epoch + 50  # Default 50-epoch decay period


def modify_module_state_dict_keys(msd: dict[str, typing.Any]) -> dict[str, typing.Any]:
    prefix = "module."
    for k in list(msd.keys()):
        if k.startswith(prefix):
            newk = k[len(prefix) :]
            msd[newk] = msd[k]
            del msd[k]
    return msd


def create_ema_model(
    net: nn.Module, resume: str | os.PathLike | None = None
) -> nn.Module:
    # def create_ema_model(net, device, name, resume=False):
    # Network definition
    net_ema = copy.deepcopy(net)

    # load weights
    if resume is not None:
        assert os.path.isfile(resume), f"Teacher Model loading path is invalid!"
        checkpoint = torch.load(resume, map_location=torch.device("cpu"))
        msd = modify_module_state_dict_keys(checkpoint["model_state_dict"])
        net_ema.load_state_dict(msd)
        print("Teacher model has been loaded from ckpt file!")
    else:
        print("Teacher model has been initialized from the student model!")

    # detach params
    for param in net_ema.parameters():
        param.detach_()

    return net_ema


def update_ema_variables(
    net: nn.Module, net_ema: nn.Module, alpha: float = 0.999
) -> None:
    # Use the true average until the exponential average is more correct
    # alpha = min(1 - 1 / (global_step + 1), alpha)
    for ema_param, param in zip(net_ema.parameters(), net.parameters()):
        ema_param.data.mul_(alpha).add_(param.data, alpha=1 - alpha)
