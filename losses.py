import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, List


class UniformityLoss(nn.Module):
    """Encourage uniform distribution of embeddings on hypersphere."""

    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """
        Args:
            embeddings: L2-normalized embeddings [batch_size, embedding_dim]
        Returns:
            uniformity_loss: scalar
        """
        batch_size = embeddings.size(0)
        if batch_size < 2:
            return torch.tensor(0.0, device=embeddings.device)

        # Pairwise cosine similarity
        sim_matrix = torch.mm(embeddings, embeddings.T)

        # Mask out self-similarity on the diagonal with -inf for exact LogSumExp
        mask = torch.eye(batch_size, device=embeddings.device, dtype=torch.bool)
        sim_matrix = sim_matrix.masked_fill(mask, float("-inf"))

        loss = torch.logsumexp(sim_matrix / self.temperature, dim=1).mean()
        return loss


class DiversityLoss(nn.Module):
    """Prevent dimensional collapse by controlling covariance spectrum."""

    def __init__(self, gamma: float = 0.1):
        super().__init__()
        self.gamma = gamma

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """
        Args:
            embeddings: L2-normalized embeddings [batch_size, embedding_dim]
        Returns:
            diversity_loss: scalar
        """
        batch_size, emb_dim = embeddings.size()
        if batch_size < 2:
            return torch.tensor(0.0, device=embeddings.device)

        centered = embeddings - embeddings.mean(dim=0, keepdim=True)
        cov = (centered.T @ centered) / (batch_size - 1)

        diag = torch.diagonal(cov)
        var_loss = F.relu(self.gamma - diag).mean()          # hinge on diagonal
        off_diag = cov - torch.diag(diag)
        cov_loss = off_diag.pow(2).sum() / emb_dim           # penalize off-diagonal

        return var_loss + cov_loss


class SeparationLoss(nn.Module):
    """Penalize proximity between different classes in embedding space."""

    def __init__(self, num_classes: int, margin: float = 0.5, momentum: float = 0.99):
        super().__init__()
        self.num_classes = num_classes
        self.margin = margin
        self.momentum = momentum
        self._initialized = False
        self.centroids = None
        self.centroid_counts = None

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            embeddings: L2-normalized embeddings [batch_size, embedding_dim]
            labels: class labels [batch_size]
        Returns:
            separation_loss: scalar
        """
        batch_size, emb_dim = embeddings.size()
        device = embeddings.device

        if not self._initialized:
            self.centroids = torch.zeros(self.num_classes, emb_dim, device=device)
            self.centroid_counts = torch.zeros(self.num_classes, device=device)
            self._initialized = True

        # Update EMA class centroids without gradients
        with torch.no_grad():
            unique_labels = torch.unique(labels)
            for label in unique_labels:
                mask = labels == label
                class_embeddings = embeddings[mask]
                if len(class_embeddings) > 0:
                    current_centroid = F.normalize(class_embeddings.mean(dim=0), p=2, dim=0)
                    if self.centroid_counts[label] == 0:
                        self.centroids[label] = current_centroid
                    else:
                        updated = (
                            self.momentum * self.centroids[label]
                            + (1.0 - self.momentum) * current_centroid
                        )
                        self.centroids[label] = F.normalize(updated, p=2, dim=0)
                    self.centroid_counts[label] += 1

        active_mask = self.centroid_counts > 0
        if active_mask.sum() < 2:
            return torch.tensor(0.0, device=device)

        # Compute Euclidean distance from batch embeddings (with grad) to detached EMA centroids
        dist_matrix = torch.cdist(embeddings, self.centroids.detach(), p=2)

        # Mask out same-class centroid and uninitialized centroids
        same_class_mask = F.one_hot(labels, num_classes=self.num_classes).bool()
        invalid_mask = same_class_mask | (~active_mask.unsqueeze(0))
        dist_matrix = dist_matrix.masked_fill(invalid_mask, float("inf"))

        min_other_dist, _ = dist_matrix.min(dim=1)
        valid_samples = torch.isfinite(min_other_dist)
        if not valid_samples.any():
            return torch.tensor(0.0, device=device)

        loss = F.relu(self.margin - min_other_dist[valid_samples]).mean()
        return loss


class HEMSLoss(nn.Module):
    """Complete HEMS loss function combining CE, Uniformity, Diversity, and Separation."""

    def __init__(
        self,
        num_classes: int,
        temperature: float = 0.1,
        lambda_u_max: float = 0.1,
        lambda_d: float = 0.05,
        lambda_s: float = 0.1,
        warmup_epochs: int = 20,
        ema_momentum: float = 0.99,
    ):
        super().__init__()
        self.uniformity_loss = UniformityLoss(temperature)
        self.diversity_loss = DiversityLoss()
        self.separation_loss = SeparationLoss(num_classes, ema_momentum)

        self.lambda_u_max = lambda_u_max
        self.lambda_d = lambda_d
        self.lambda_s = lambda_s
        self.warmup_epochs = warmup_epochs

        self.current_epoch = 0
        self.num_classes = num_classes

    def step(self) -> None:
        """Advance warmup counter by one epoch."""
        self.current_epoch += 1

    def get_lambda_u(self) -> float:
        """Linear warmup schedule for uniformity weight."""
        if self.warmup_epochs <= 0 or self.current_epoch >= self.warmup_epochs:
            return self.lambda_u_max
        return self.lambda_u_max * (self.current_epoch / self.warmup_epochs)

    def forward(
        self, embeddings: torch.Tensor, labels: torch.Tensor, logits: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        ce_loss = F.cross_entropy(logits, labels)
        u_loss = self.uniformity_loss(embeddings)
        lambda_u = self.get_lambda_u()
        d_loss = self.diversity_loss(embeddings)
        s_loss = self.separation_loss(embeddings, labels)

        total_loss = (
            ce_loss
            + lambda_u * u_loss
            + self.lambda_d * d_loss
            + self.lambda_s * s_loss
        )

        return total_loss, {
            "ce_loss": ce_loss.item(),
            "uniformity_loss": u_loss.item(),
            "diversity_loss": d_loss.item(),
            "separation_loss": s_loss.item(),
            "lambda_u": lambda_u,
        }


class BaselineLoss(nn.Module):
    """Standard Cross-Entropy baseline."""

    def __init__(self):
        super().__init__()

    def forward(
        self, embeddings: torch.Tensor, labels: torch.Tensor, logits: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        ce_loss = F.cross_entropy(logits, labels)
        return ce_loss, {"ce_loss": ce_loss.item()}


class AlignUniformLoss(nn.Module):
    """Baseline: Cross-Entropy + Alignment & Uniformity on Hypersphere (Wang & Isola, ICML 2020)."""

    def __init__(self, lambda_align: float = 0.05, lambda_unif: float = 0.1, t: float = 2.0):
        super().__init__()
        self.lambda_align = lambda_align
        self.lambda_unif = lambda_unif
        self.t = t

    def forward(
        self, embeddings: torch.Tensor, labels: torch.Tensor, logits: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        ce_loss = F.cross_entropy(logits, labels)

        # Uniformity: log E[exp(-t * ||z_i - z_j||^2)]
        if embeddings.size(0) > 1:
            sq_pdist = torch.pdist(embeddings, p=2).pow(2)
            unif_loss = sq_pdist.mul(-self.t).exp().mean().clamp(min=1e-12).log()
        else:
            unif_loss = torch.tensor(0.0, device=embeddings.device)

        # Supervised Alignment: E_{y_i == y_j}[||z_i - z_j||^2]
        same_label = (labels.unsqueeze(0) == labels.unsqueeze(1)).triu(diagonal=1)
        if same_label.any():
            dist_mat = torch.cdist(embeddings, embeddings, p=2).pow(2)
            align_loss = dist_mat[same_label].mean()
        else:
            align_loss = torch.tensor(0.0, device=embeddings.device)

        total_loss = ce_loss + self.lambda_align * align_loss + self.lambda_unif * unif_loss
        return total_loss, {
            "ce_loss": ce_loss.item(),
            "align_loss": align_loss.item(),
            "unif_loss": unif_loss.item(),
        }


class LogitAdjustmentLoss(nn.Module):
    """Long-Tail Baseline: Post-hoc/Training Logit Adjustment (Menon et al., ICLR 2021)."""

    def __init__(self, class_counts: List[int], tau: float = 1.0):
        super().__init__()
        counts = torch.tensor(class_counts, dtype=torch.float32).clamp(min=1.0)
        priors = counts / counts.sum()
        self.register_buffer("log_priors", torch.log(priors) * tau)

    def forward(
        self, embeddings: torch.Tensor, labels: torch.Tensor, logits: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        adjusted_logits = logits + self.log_priors.to(logits.device)
        loss = F.cross_entropy(adjusted_logits, labels)
        return loss, {"ce_loss": loss.item()}


def create_loss(name: str, num_classes: int, **kwargs) -> nn.Module:
    """Factory function to create loss functions."""
    if name == "baseline":
        return BaselineLoss()
    elif name == "hems":
        return HEMSLoss(num_classes, **kwargs)
    elif name == "align_uniform":
        return AlignUniformLoss(
            lambda_align=kwargs.get("lambda_align", 0.05),
            lambda_unif=kwargs.get("lambda_unif", 0.1),
            t=kwargs.get("t", 2.0),
        )
    elif name == "logit_adj":
        if "class_counts" not in kwargs:
            raise ValueError("LogitAdjustmentLoss requires 'class_counts' argument.")
        return LogitAdjustmentLoss(
            class_counts=kwargs["class_counts"],
            tau=kwargs.get("tau", 1.0),
        )
    else:
        raise ValueError(f"Unknown loss: {name}")