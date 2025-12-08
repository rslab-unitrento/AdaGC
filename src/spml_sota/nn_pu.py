import torch
from torch import nn

from ._utils import Vector


class NNPURisk(nn.Module):
    """Multilabel implementation of Non-negative PU (nnPU) risk as in [1]. This
    works both for single-label and multi-label classification.


    [1] Ryuichi Kiryo, Gang Niu, Marthinus Christoffel du Plessis, and Masashi
        Sugiyama. "Positive-Unlabeled Learning with Non-Negative Risk Estimator."
        Advances in neural information processing systems. 2017.
    """

    def __init__(
        self,
        prior: list[float] | Vector | torch.Tensor,
        # gamma does not matter if Adam is used
        gamma: list[float] | Vector | torch.Tensor = [1.0],
        beta: float | torch.Tensor = 0.0,
        **kwargs,
    ):
        super(NNPURisk, self).__init__()
        if not isinstance(prior, torch.Tensor):
            prior = torch.as_tensor(prior, dtype=torch.float32)
        if not isinstance(gamma, torch.Tensor):
            gamma = torch.as_tensor(gamma, dtype=torch.float32)
        if not isinstance(beta, torch.Tensor):
            beta = torch.as_tensor(beta, dtype=torch.float32)

        if (prior <= 0).any() or (prior >= 1).any():
            raise ValueError("The class priors should be in range (0, 1)")

        # Beta in binary classification is a metaparameter ranging in [0, prior]
        # To avoid tuning it for all classes, let's define it as a scalar in [0, 1]
        # defining the proportion of prior of each class to consider.
        if (beta < 0).any() or (beta > 1).any():
            raise ValueError("beta should be in range (0, 1)")

        self.prior: torch.Tensor
        self.gamma: torch.Tensor
        self.beta: torch.Tensor

        # Add batch dimension
        beta = prior * beta  # see comment above
        if prior.ndim == 1:
            prior = prior.unsqueeze(0)  # 1 x C
        else:
            beta = beta.squeeze(0)
            assert beta.ndim == 1, f"{prior=} or {beta=} are not properly shaped"
        self.register_buffer("prior", prior)
        self.register_buffer("gamma", gamma)
        self.register_buffer("beta", beta)

    def forward(self, logits: torch.Tensor, target: torch.Tensor, *args: torch.Tensor) -> torch.Tensor:
        # y_pred -> B x C
        # y_true -> B x C
        # prior  -> 1 x C
        positive = (target == 1).float()
        unlabeled = (target == 0).float()

        P_size = torch.clip(torch.sum(positive, dim=0, keepdim=True), min=1)
        u_size = torch.clip(torch.sum(unlabeled, dim=0, keepdim=True), min=1)

        y_positive = torch.sigmoid(-logits)
        y_unlabeled = torch.sigmoid(logits)

        positive_risk = (self.prior * y_positive * positive / P_size).sum(dim=0)
        negative_risk = ((unlabeled / u_size - self.prior * positive / P_size) * y_unlabeled).sum(dim=0)

        check = negative_risk < -self.beta
        risk = positive_risk + negative_risk
        risk[check] = -self.gamma * negative_risk[check]

        return risk.mean()
