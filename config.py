import os
from dataclasses import dataclass, field
from typing import List, Dict, Optional
import torch


@dataclass
class Config:
    # Data paths
    data_root: str = "E:/datasets"

    # Model parameters
    embedding_dim: int = 128
    num_classes_cifar10: int = 10
    num_classes_cifar100: int = 100
    architectures: List[str] = field(default_factory=lambda: ["resnet18", "mobilenet_v2"])

    # Training parameters (strictly unified across all regimes as reported in the paper)
    epochs: int = 200
    batch_size: int = 128
    learning_rate: float = 0.1
    eta_min: float = 1e-5
    weight_decay: float = 5e-4
    momentum: float = 0.9

    # HEMS hyperparameters
    temperature: float = 0.1
    lambda_u_max: float = 0.1
    lambda_d: float = 0.05
    lambda_s: float = 0.1
    warmup_epochs: int = 20
    ema_momentum: float = 0.99

    # Baseline hyperparameters (Align+Uniform & Logit Adjustment)
    au_lambda_align: float = 0.05
    au_lambda_unif: float = 0.1
    au_t: float = 2.0
    la_tau: float = 1.0

    # Quantization & coverage evaluation parameters
    num_centroids: int = 256
    eta_values: List[float] = field(default_factory=lambda: [0.05, 0.1])
    a_values: List[float] = field(default_factory=lambda: [0.001, 0.005, 0.01])

    # 5 independent seeds for statistical significance (paired t-test & Wilcoxon)
    seeds_cifar10: List[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])
    seeds_cifar100: List[int] = field(default_factory=lambda: [0, 1, 2, 3, 4])

    # Optional regime-specific epoch overrides (defaults to self.epochs = 200)
    epochs_by_regime: Dict[str, int] = field(default_factory=dict)

    # Device
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # Optional CIFAR-10-C path
    cifar10_c_path: Optional[str] = None

    def __post_init__(self):
        """Initialize uniform 200-epoch schedule across all regimes."""
        if not self.epochs_by_regime:
            regimes = [
                "balanced_100",
                "scarcity_30",
                "scarcity_10",
                "scarcity_05",
                "longtail_10",
                "longtail_50",
            ]
            for ds in ["cifar10", "cifar100"]:
                for reg in regimes:
                    self.epochs_by_regime[f"{ds}_{reg}"] = self.epochs

    def get_epochs(self, dataset: str, regime: str) -> int:
        """Return number of training epochs for a given dataset and regime."""
        key = f"{dataset}_{regime}"
        return self.epochs_by_regime.get(key, self.epochs)