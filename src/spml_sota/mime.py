import torch
import torch.nn.functional as F
from torch import distributed, distributions, nn
from torch.utils import data

from ._lac_model_utils import GroupWiseLinear, build_backbone, build_encoder


class MIMELoss(nn.Module):
    """MIME Loss based on the Variational Information Bottleneck (VIB)."""

    def __init__(self, mime_beta: float):
        super(MIMELoss, self).__init__()
        self.mime_beta = mime_beta

    def forward(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        dists: tuple[distributions.Distribution, distributions.Distribution],
        # ) -> tuple[torch.Tensor, torch.Tensor]:
    ) -> torch.Tensor:
        latent_dist, latent_prior_dist = dists
        bce_loss = F.binary_cross_entropy_with_logits(logits, target, reduction="mean")
        kld_loss = distributions.kl_divergence(latent_dist, latent_prior_dist).mean()

        return bce_loss + self.mime_beta * kld_loss
        # return bce_loss + self.mime_beta * kld_loss, kld_loss


class MIME_AELR_Loss(nn.Module):
    def __init__(
        self,
        mime_beta: float,
        num_examp: int,
        num_classes: int = 10,
        elr_beta: float = 0.3,
        elr_lambda: float = 0.5,
        elr_gamma: float = 0.5,
        elr_remove_positive: bool = True,
    ):
        super(MIME_AELR_Loss, self).__init__()
        self.mime_beta = mime_beta

        self.num_classes = num_classes
        self._lambda = elr_lambda
        self.beta = elr_beta
        self.gamma = elr_gamma
        self.remove_positive = elr_remove_positive
        self.labels: torch.Tensor

        self.register_buffer("labels", torch.zeros(num_examp, self.num_classes, dtype=torch.float))

    def forward(
        self,
        logits: torch.Tensor,
        logits_tea: torch.Tensor,
        ids: torch.Tensor,
        target: torch.Tensor,
        student_predicts: torch.Tensor,
        dists: tuple[distributions.Distribution, distributions.Distribution],
        trigger: bool = False,
        mixup_lambda: float = 1,
        mixup_index: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # MIME loss
        latent_dist, latent_prior_dist = dists
        bce_loss = F.binary_cross_entropy_with_logits(logits, target, reduction="mean")
        kld_loss = distributions.kl_divergence(latent_dist, latent_prior_dist).mean()

        # ELR loss
        if trigger:
            # # student predictions for calculating ELR
            y_pred = F.sigmoid(logits)
            y_pred = y_pred + (y_pred < 0.5) * 1e-4 - (y_pred >= 0.5) * 1e-4
            # # # teacher regularization
            y_pred_tea = F.sigmoid(logits_tea)
            y_pred_tea = y_pred_tea + (y_pred_tea < 0.5) * 1e-4 - (y_pred_tea >= 0.5) * 1e-4
            y_pred_tea_ = y_pred_tea.detach()
            y_pesudo = self.gamma * y_pred_tea_ + (1 - self.gamma) * self.labels[ids]
            if mixup_lambda < 1:
                y_pesudo = mixup_lambda * y_pesudo + (1 - mixup_lambda) * y_pesudo[mixup_index]
            # ELR
            if self.remove_positive:
                elr_reg = ((1 - (y_pesudo * y_pred)).log() * (1 - target)).sum() / (1 - target).sum()
            else:
                elr_reg = (1 - (y_pesudo * y_pred)).log().mean()
        else:
            elr_reg = torch.scalar_tensor(0)

        final_loss = bce_loss + self.mime_beta * kld_loss + self._lambda * elr_reg

        # smoothed student predictions as pseudo labels
        y_pred_ = student_predicts + (student_predicts < 0.5) * 1e-4 - (student_predicts >= 0.5) * 1e-4
        y_pred_ = y_pred_.detach()
        self.labels[ids] = self.beta * self.labels[ids] + (1 - self.beta) * y_pred_

        return final_loss, bce_loss, kld_loss, elr_reg


def score(logit: torch.Tensor) -> torch.Tensor:
    """Compute the MIME identifiable score function on the batch of current logits"""
    pos_logprob = F.logsigmoid(logit)
    neg_logprob = F.logsigmoid(-logit)
    return pos_logprob - neg_logprob


# # # # # # build model # # # # # #
class MIMEModel(nn.Module):
    def __init__(
        self,
        backbone: nn.Module,
        encoder: nn.Module,
        num_class: int,
        trainable_latent_prior: bool = False,
    ):
        super().__init__()
        self.backbone = backbone
        self.encoder = encoder
        self.num_class = num_class
        self.feat_dim = encoder.d_model // 2
        # self.norm = nn.LayerNorm(encoder.d_model)

        hidden_dim = encoder.d_model
        self.query_embed = nn.Embedding(num_class, hidden_dim)
        self.fc = GroupWiseLinear(num_class, self.feat_dim, bias=True)

        latent_prior_mu = torch.zeros(1, self.num_class, self.feat_dim)
        latent_prior_logvar = torch.zeros(1, self.num_class, self.feat_dim)

        if trainable_latent_prior:
            self.latent_prior_mu = nn.Parameter(latent_prior_mu)
            self.latent_prior_logvar = nn.Parameter(latent_prior_logvar)
        else:
            self.register_buffer("latent_prior_mu", latent_prior_mu)
            self.register_buffer("latent_prior_logvar", latent_prior_logvar)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, distributions.Distribution, distributions.Distribution]:
        src: torch.Tensor
        src, pos = self.backbone(x)
        # src = self.norm(src.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)

        query_input = self.query_embed.weight
        hs, _ = self.encoder(src, query_input, pos)  # 1,B,nc,dx2

        mu = hs[0, ..., : self.feat_dim]  # B,nc,d
        std = F.softplus(hs[0, ..., self.feat_dim :] - 5, beta=1)  # B,nc,d
        latent_dist = distributions.Independent(distributions.Normal(mu, std), 1)

        latent_prior_std = (0.5 * self.latent_prior_logvar).exp()
        latent_prior_dist = distributions.Independent(distributions.Normal(self.latent_prior_mu, latent_prior_std), 1)

        encoding = latent_dist.rsample()  # B,nc,d

        out = self.fc(encoding)

        return out, latent_dist, latent_prior_dist


def build_MIMEModel(
    resnet_model: nn.Module,
    num_class: int,
    feat_dim: int,
    img_size: int,
    trainable_latent_prior: bool = False,
) -> MIMEModel:
    backbone = build_backbone(resnet_model, hidden_dim=feat_dim, img_size=img_size)
    encoder = build_encoder(feat_dim)

    return MIMEModel(
        backbone=backbone,
        encoder=encoder,
        num_class=num_class,
        trainable_latent_prior=trainable_latent_prior,
    )


def forward(
    model: MIMEModel,
    batch: dict[str, torch.Tensor],
    # pseudo_labels: torch.Tensor,
    # current_epoch: int,
    # mime_epochs_warmup: int,
    # mime_tau: float,
) -> tuple[torch.Tensor, tuple[distributions.Distribution, distributions.Distribution]]:
    logits, latent_dist, latent_prior_dist = model(batch["image"])

    # if current_epoch >= mime_epochs_warmup:
    #     scores = score(logits)
    #     batch_ids, class_ids = torch.where(scores > mime_tau)
    #     pseudo_labels[batch["id"][batch_ids], class_ids] = 1.0

    return logits, (latent_dist, latent_prior_dist)


def on_train_epoch_end(
    train_dataloader: data.DataLoader,
    current_epoch: int,
    mime_epochs_warmup: int,
    model: MIMEModel,
    mime_tau: float,
    pseudo_labels: torch.Tensor,
):
    if current_epoch >= mime_epochs_warmup:
        with torch.inference_mode():
            for batch in train_dataloader:
                imgs, ids = (
                    batch["image"].to(pseudo_labels.device),
                    batch["id"].to(pseudo_labels.device),
                )

                # forward pass
                logits, *_ = model(imgs)
                scores = score(logits)

                batch_ids, class_ids = torch.where(scores > mime_tau)

                pseudo_labels[ids[batch_ids], class_ids] = 1.0
        if distributed.is_initialized() and distributed.get_world_size() > 1:
            distributed.all_reduce(pseudo_labels, distributed.ReduceOp.SUM)
            pseudo_labels[pseudo_labels > 1] = 1
