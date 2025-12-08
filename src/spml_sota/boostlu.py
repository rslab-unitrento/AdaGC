import torch
import torch.nn as nn
import torch.nn.functional as F


class BoostLUModel(nn.Module):
    def __init__(
        self,
        model: nn.Module,
        freeze_feature_extractor: bool = False,
        feat_dim: int = 2048,
        num_classes: int = 1000,
        alpha: float = 5.0,
    ):
        super(BoostLUModel, self).__init__()

        feature_extractor = torch.nn.Sequential(*list(model.children())[:-2])

        if freeze_feature_extractor:
            for param in feature_extractor.parameters():
                param.requires_grad = False

        self.feature_extractor = feature_extractor
        self.header = nn.Conv2d(feat_dim, num_classes, 1)  # CAM layer
        self.alpha = alpha

    def unfreeze_feature_extractor(self) -> None:
        for param in self.feature_extractor.parameters():
            param.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.feature_extractor(x)
        CAM = self.header(feats)
        CAM = torch.where(CAM > 0, CAM * self.alpha, CAM)  # BoostLU operation
        logits = F.adaptive_avg_pool2d(CAM, 1).squeeze((-2, -1))
        return logits
