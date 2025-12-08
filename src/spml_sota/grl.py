import torch
import torch.nn as nn
import torch.nn.functional as F

LOG_EPSILON = 1e-7


# # # # # GRLoss function # # # # #
def neg_log(x: torch.Tensor) -> torch.Tensor:
    return -torch.log(x + LOG_EPSILON)


def loss1(x: torch.Tensor, q: float | torch.Tensor) -> torch.Tensor:
    return (1 - torch.pow(x, q)) / q


def loss2(x: torch.Tensor, q: float | torch.Tensor) -> torch.Tensor:
    return (1 - torch.pow(1 - x, q)) / q


# # # # # weights estimation # # # # #
# weight for the loss of the negative sample part: K for (y=1|s=0), 1-K for (y=0|s=0)
def KFunction(p: torch.Tensor, w: float, b: float) -> torch.Tensor:
    return 1 / (1 + torch.exp(-(w * p + b)))


# weight for each element, equally applied to (y=1|s=1) and (y=0|s=1)
def VFunction(p: torch.Tensor, mu: float, sigma: float) -> torch.Tensor:
    return torch.exp(-0.5 * ((p - mu) / sigma) ** 2)


class GRLoss(nn.Module):
    def __init__(
        self,
        gr_linear_init: int = 10,  # length of the early learning stage
        gr_beta: list = [0, -2, 2, -2],  # [w_0,b_0,w_max,b_max]   10,-8?
        gr_alpha: list = [0.5, 2.0, 0.8, 0.5],  # [mu_0,sigma_0,mu_max,sigma_max]
        gr_q: list = [0.01, 1.0],  # [q2,q3]
    ):
        super(GRLoss, self).__init__()
        self.init_num = gr_linear_init
        self.w_0, self.b_0, self.w_max, self.b_max = gr_beta
        self.mu_0, self.sigma_0, self.mu_max, self.sigma_max = gr_alpha
        self.q2, self.q3 = gr_q

    def on_train_epoch_start(self, current_epoch: int, max_epochs: int):
        self.w = self.w_0 + (self.w_max - self.w_0) * max((current_epoch - self.init_num - 1), 0) / (
            max_epochs - self.init_num
        )
        self.b = self.b_0 + (self.b_max - self.b_0) * max((current_epoch - self.init_num - 1), 0) / (
            max_epochs - self.init_num
        )
        self.mu = self.mu_0 + (self.mu_max - self.mu_0) * max((current_epoch - self.init_num), 0) / (
            max_epochs - self.init_num
        )
        self.sigma = self.sigma_0 + (self.sigma_max - self.sigma_0) * max((current_epoch - self.init_num), 0) / (
            max_epochs - self.init_num
        )

    def forward(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        *args: torch.Tensor,
    ) -> torch.Tensor:
        preds = torch.sigmoid(torch.clamp(logits, min=-10, max=8))
        # K = self.k_function(preds.detach())
        K = KFunction(preds.detach(), self.w, self.b).to(preds.dtype)
        V = VFunction(preds.detach(), self.mu, self.sigma).to(preds.dtype)

        loss_mtx = torch.zeros_like(logits)
        # positive samples
        loss_mtx[target == 1] = -F.logsigmoid(logits[target == 1]).to(loss_mtx.dtype)
        # unlabeled samples
        l1 = loss1(preds[target == 0], self.q2).to(preds.dtype)
        l2 = loss2(preds[target == 0], self.q3).to(preds.dtype)
        loss_mtx[target == 0] = V[target == 0] * (K[target == 0] * l1 + (1 - K[target == 0]) * l2)
        main_loss = loss_mtx.mean()
        return main_loss
