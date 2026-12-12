import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18, mobilenet_v2
from typing import List


class CIFARResNet18(nn.Module):
    """ResNet-18 adapted for CIFAR-10/100 (32x32 images)."""

    def __init__(self, embedding_dim: int = 128, num_classes: int = 10):
        super().__init__()

        # Load ResNet-18 without pretrained weights
        self.resnet = resnet18(weights=None)

        # Modify first conv layer for CIFAR (32x32 images)
        self.resnet.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.resnet.maxpool = nn.Identity()  # Remove maxpool

        # Remove the final classification layer
        self.resnet.fc = nn.Identity()
        self.feature_dim = 512

        # Projection MLP
        self.projection = nn.Sequential(
            nn.Linear(self.feature_dim, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, embedding_dim),
        )

        # Linear classifier on unit hypersphere
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(self, x: torch.Tensor):
        features = self.resnet(x)
        if features.dim() > 2:
            features = features.view(features.size(0), -1)

        embeddings = self.projection(features)
        embeddings = F.normalize(embeddings, p=2, dim=1)
        logits = self.classifier(embeddings)

        return embeddings, logits


class CIFARMobileNetV2(nn.Module):
    """MobileNetV2 adapted for CIFAR-10/100 (32x32 images)."""

    def __init__(self, embedding_dim: int = 128, num_classes: int = 10):
        super().__init__()

        # Load MobileNetV2 without pretrained weights
        self.backbone = mobilenet_v2(weights=None)

        # Adapt first conv stride for 32x32 resolution (stride=1 instead of 2)
        self.backbone.features[0][0].stride = (1, 1)
        self.feature_dim = self.backbone.last_channel  # 1280
        self.backbone.classifier = nn.Identity()

        # Identical Projection MLP for fair cross-architecture comparison
        self.projection = nn.Sequential(
            nn.Linear(self.feature_dim, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, embedding_dim),
        )

        # Linear classifier on unit hypersphere
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(self, x: torch.Tensor):
        features = self.backbone(x)
        if features.dim() > 2:
            features = features.view(features.size(0), -1)

        embeddings = self.projection(features)
        embeddings = F.normalize(embeddings, p=2, dim=1)
        logits = self.classifier(embeddings)

        return embeddings, logits


from typing import List, Optional

class MLP(nn.Module):
    """Simple MLP for tabular data."""

    def __init__(
        self,
        input_dim: int,
        embedding_dim: int = 128,
        num_classes: int = 10,
        hidden_dims: Optional[List[int]] = None,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [512, 256]

        layers = []
        prev_dim = input_dim



def create_model(arch: str, embedding_dim: int = 128, num_classes: int = 10) -> nn.Module:
    """Factory function to create backbone models."""
    arch = arch.lower()
    if arch == "resnet18":
        return CIFARResNet18(embedding_dim=embedding_dim, num_classes=num_classes)
    elif arch in ("mobilenet_v2", "mobilenetv2"):
        return CIFARMobileNetV2(embedding_dim=embedding_dim, num_classes=num_classes)
    else:
        raise ValueError(f"Unknown architecture: {arch}. Supported: 'resnet18', 'mobilenet_v2'.")
