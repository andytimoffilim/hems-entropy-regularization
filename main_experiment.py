import os
import json
import time
import pickle
from datetime import datetime
from typing import List, Dict, Optional

import torch
import numpy as np
import pandas as pd

from config import Config
from data_loader import CIFAR10DataLoader, CIFAR100DataLoader
from models import create_model
from losses import create_loss
from train import Trainer, set_seed
from evaluate import EmbeddingAnalyzer


class OptimizedExperimentRunner:
    """Runner for multi-seed, multi-architecture, and multi-baseline HEMS experiments."""

    def __init__(self, config: Config, resume_csv: Optional[str] = None):
        self.config = config
        self.results: List[Dict] = []
        self.completed_keys = set()
        self.device = config.device
        self.start_time = time.time()

        os.makedirs("./results", exist_ok=True)
        os.makedirs("./checkpoints", exist_ok=True)
        os.makedirs("./embeddings", exist_ok=True)

        # Resume from existing CSV if provided
        if resume_csv and os.path.exists(resume_csv):
            df_prev = pd.read_csv(resume_csv)
            self.results = df_prev.to_dict(orient="records")
            for row in self.results:
                key = (
                    row.get("arch", "resnet18"),
                    row["dataset"],
                    row["regime"],
                    row["method"],
                    int(row["seed"]),
                )
                self.completed_keys.add(key)
            print(f"📂 Resumed {len(self.results)} completed runs from {resume_csv}")

        # Save reproducible config snapshot
        with open("./results/config_saved.json", "w", encoding="utf-8") as f:
            config_dict = {
                k: v for k, v in config.__dict__.items() if not k.startswith("_")
            }
            json.dump(config_dict, f, indent=2)

        self.cifar10_loader = CIFAR10DataLoader(
            config.data_root, config.batch_size
        )
        self.cifar100_loader = CIFAR100DataLoader(
            config.data_root, config.batch_size
        )

        self.analyzer = EmbeddingAnalyzer(
            config.embedding_dim, config.num_centroids
        )

        self.run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.intermediate_csv = f"./results/results_intermediate_{self.run_timestamp}.csv"

        self.completed = 0
        self.total = 0

    def save_intermediate_results(self) -> None:
        """Persist results after every single run."""
        if self.results:
            df = pd.DataFrame(self.results)
            df.to_csv(self.intermediate_csv, index=False)

    def save_final_results(self) -> Optional[pd.DataFrame]:
        """Save final aggregated CSV."""
        if self.results:
            df = pd.DataFrame(self.results)
            filename = f"./results/results_final_{self.run_timestamp}.csv"
            df.to_csv(filename, index=False)
            print(f"\n✅ Final results saved to {filename}")
            return df
        return None

    def _build_loss(self, method: str, num_classes: int, epochs: int, class_counts: List[int]):
        """Instantiate loss function for a given method."""
        if method == "baseline":
            return create_loss("baseline", num_classes)
        elif method == "hems":
            return create_loss(
                "hems",
                num_classes,
                temperature=self.config.temperature,
                lambda_u_max=self.config.lambda_u_max,
                lambda_d=self.config.lambda_d,
                lambda_s=self.config.lambda_s,
                warmup_epochs=min(self.config.warmup_epochs, max(1, epochs // 5)),
                ema_momentum=self.config.ema_momentum,
            )
        elif method == "align_uniform":
            return create_loss(
                "align_uniform",
                num_classes,
                lambda_align=self.config.au_lambda_align,
                lambda_unif=self.config.au_lambda_unif,
                t=self.config.au_t,
            )
        elif method == "logit_adj":
            return create_loss(
                "logit_adj",
                num_classes,
                class_counts=class_counts,
                tau=self.config.la_tau,
            )
        else:
            raise ValueError(f"Unsupported method: {method}")

    def run_experiment(
        self,
        arch: str,
        dataset_name: str,
        regime_name: str,
        fraction: float,
        imbalance_ratio: Optional[int],
        seeds: List[int],
        methods: List[str],
        num_classes: int,
        dataloader,
        epochs: int,
    ) -> None:
        """Run all seeds and methods for a specific architecture, dataset, and regime."""
        print(f"\n{'=' * 70}")
        print(f"ARCH: {arch} | DATASET: {dataset_name} | REGIME: {regime_name}")
        print(f"Methods: {methods} | Epochs: {epochs} | Seeds: {seeds}")
        print(f"{'=' * 70}")

        train_set, test_set = dataloader.load_full_data()
        train_subset, val_subset = dataloader.create_validation_split(train_set)

        for seed in seeds:
            set_seed(seed)

            if "scarcity" in regime_name:
                train_dataset = dataloader.create_label_scarcity_split(
                    train_subset, fraction, seed
                )
            elif "longtail" in regime_name:
                train_dataset = dataloader.create_long_tailed_split(
                    train_subset, imbalance_ratio, seed
                )
            else:
                train_dataset = train_subset

            class_counts = dataloader.get_class_counts(train_dataset, num_classes)
            dataloaders = dataloader.get_dataloaders(
                train_dataset, val_subset, test_set
            )

            for method in methods:
                self.completed += 1
                run_key = (arch, dataset_name, regime_name, method, int(seed))
                if run_key in self.completed_keys:
                    print(f"  [{self.completed}/{self.total}] Skipping already completed: {run_key}")
                    continue

                print(f"\n  [{self.completed}/{self.total}] Arch={arch} | Method={method} | Seed={seed}")
                set_seed(seed)

                model = create_model(
                    arch=arch,
                    embedding_dim=self.config.embedding_dim,
                    num_classes=num_classes,
                ).to(self.device)

                loss_fn = self._build_loss(method, num_classes, epochs, class_counts)

                save_dir = f"./checkpoints/{arch}/{dataset_name}/{regime_name}/{method}/seed_{seed}"
                trainer_config = {
                    "device": self.device,
                    "learning_rate": self.config.learning_rate,
                    "eta_min": self.config.eta_min,
                    "momentum": self.config.momentum,
                    "weight_decay": self.config.weight_decay,
                    "epochs": epochs,
                }
                trainer = Trainer(model, loss_fn, trainer_config, save_dir)

                start_time = time.time()
                trainer.train(dataloaders["train"], dataloaders["val"], epochs)
                train_time = time.time() - start_time

                # Load best validation checkpoint before test & geometry evaluation
                best_checkpoint = trainer.get_best_checkpoint_path()
                if best_checkpoint:
                    trainer.load_checkpoint(best_checkpoint)

                # Evaluate on validation and official test split
                _, val_acc, val_f1 = trainer.evaluate(dataloaders["val"])
                _, test_acc, test_f1 = trainer.evaluate(dataloaders["test"])

                # Compute embedding geometry metrics
                train_embeddings, train_labels = self.analyzer.extract_embeddings(
                    model, dataloaders["train"], self.device
                )
                test_embeddings, test_labels = self.analyzer.extract_embeddings(
                    model, dataloaders["test"], self.device
                )
                geometry_metrics = self.analyzer.compute_all_metrics(
                    train_embeddings, test_embeddings, train_labels, test_labels
                )

                result = {
                    "arch": arch,
                    "dataset": dataset_name,
                    "regime": regime_name,
                    "method": method,
                    "seed": seed,
                    "epochs": epochs,
                    "val_acc": val_acc,
                    "val_f1": val_f1,
                    "test_acc": test_acc,
                    "test_f1": test_f1,
                    "train_time_min": round(train_time / 60.0, 2),
                    **geometry_metrics,
                }
                self.results.append(result)
                self.completed_keys.add(run_key)
                self.save_intermediate_results()

                if self._is_critical_experiment(arch, dataset_name, regime_name, method):
                    self.save_embeddings(
                        train_embeddings,
                        test_embeddings,
                        train_labels,
                        test_labels,
                        arch,
                        dataset_name,
                        regime_name,
                        method,
                        seed,
                    )

                print(
                    f"  ✅ Done ({train_time / 60:.1f}m) | "
                    f"Test Acc: {test_acc:.4f}, Test F1: {test_f1:.4f} | "
                    f"EffRank: {geometry_metrics['effective_rank']:.2f}, R_hat: {geometry_metrics['R_hat']:.4f}"
                )

    def _is_critical_experiment(self, arch: str, dataset: str, regime: str, method: str) -> bool:
        """Save raw embeddings only for key representative regimes."""
        if arch != "resnet18":
            return False
        critical = {
            ("cifar10", "scarcity_05", "baseline"),
            ("cifar10", "scarcity_05", "hems"),
            ("cifar100", "longtail_10", "baseline"),
            ("cifar100", "longtail_10", "hems"),
            ("cifar100", "longtail_50", "baseline"),
            ("cifar100", "longtail_50", "hems"),
        }
        return (dataset, regime, method) in critical

    def save_embeddings(
        self,
        train_emb: np.ndarray,
        test_emb: np.ndarray,
        train_labels: np.ndarray,
        test_labels: np.ndarray,
        arch: str,
        dataset: str,
        regime: str,
        method: str,
        seed: int,
    ) -> None:
        """Save compressed embeddings for downstream analysis."""
        save_dir = f"./embeddings/{arch}/{dataset}/{regime}/{method}/seed_{seed}"
        os.makedirs(save_dir, exist_ok=True)
        np.savez_compressed(
            os.path.join(save_dir, "embeddings.npz"),
            train_embeddings=train_emb,
            test_embeddings=test_emb,
            train_labels=train_labels,
            test_labels=test_labels,
        )

    def build_experiment_grid(self) -> List[Dict]:
        """Construct full symmetric experiment grid across datasets, regimes, baselines, and architectures."""
        grid = []
        regimes_spec = [
            ("balanced_100", 1.0, None, ["baseline", "hems", "align_uniform"]),
            ("scarcity_30", 0.30, None, ["baseline", "hems"]),
            ("scarcity_10", 0.10, None, ["baseline", "hems"]),
            ("scarcity_05", 0.05, None, ["baseline", "hems", "align_uniform"]),
            ("longtail_10", 1.0, 10, ["baseline", "hems", "align_uniform", "logit_adj"]),
            ("longtail_50", 1.0, 50, ["baseline", "hems", "align_uniform", "logit_adj"]),
        ]

        # 1. Primary backbone: ResNet-18 (full grid on both CIFAR-10 and CIFAR-100, 5 seeds)
        for ds_name, num_classes, loader, seeds in [
            ("cifar10", 10, self.cifar10_loader, self.config.seeds_cifar10),
            ("cifar100", 100, self.cifar100_loader, self.config.seeds_cifar100),
        ]:
            for reg_name, frac, ir, methods in regimes_spec:
                grid.append(
                    {
                        "arch": "resnet18",
                        "dataset": ds_name,
                        "regime": reg_name,
                        "fraction": frac,
                        "imbalance": ir,
                        "seeds": seeds,
                        "methods": methods,
                        "num_classes": num_classes,
                        "loader": loader,
                        "epochs": self.config.get_epochs(ds_name, reg_name),
                    }
                )

        # 2. Secondary backbone: MobileNetV2 (representative stress regimes for cross-architecture validation)
        mobilenet_regimes = [
            ("balanced_100", 1.0, None, ["baseline", "hems"]),
            ("scarcity_05", 0.05, None, ["baseline", "hems"]),
            ("longtail_10", 1.0, 10, ["baseline", "hems"]),
            ("longtail_50", 1.0, 50, ["baseline", "hems"]),
        ]
        for ds_name, num_classes, loader, seeds in [
            ("cifar10", 10, self.cifar10_loader, self.config.seeds_cifar10),
            ("cifar100", 100, self.cifar100_loader, self.config.seeds_cifar100),
        ]:
            for reg_name, frac, ir, methods in mobilenet_regimes:
                grid.append(
                    {
                        "arch": "mobilenet_v2",
                        "dataset": ds_name,
                        "regime": reg_name,
                        "fraction": frac,
                        "imbalance": ir,
                        "seeds": seeds,
                        "methods": methods,
                        "num_classes": num_classes,
                        "loader": loader,
                        "epochs": self.config.get_epochs(ds_name, reg_name),
                    }
                )
        return grid

    def run_all(self) -> Optional[pd.DataFrame]:
        """Execute all scheduled experiments."""
        print("=" * 70)
        print("HEMS REVISION EXPERIMENTS (5 SEEDS + BASELINES + MULTI-ARCH)")
        print("=" * 70)
        print(f"Device: {self.device}")
        if self.device == "cuda":
            print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CIFAR-10 Seeds: {self.config.seeds_cifar10}")
        print(f"CIFAR-100 Seeds: {self.config.seeds_cifar100}")

        experiments = self.build_experiment_grid()
        self.total = sum(len(exp["seeds"]) * len(exp["methods"]) for exp in experiments)
        print(f"Total scheduled runs: {self.total} (already completed: {len(self.completed_keys)})")
        print("=" * 70)

        for exp in experiments:
            self.run_experiment(
                arch=exp["arch"],
                dataset_name=exp["dataset"],
                regime_name=exp["regime"],
                fraction=exp["fraction"],
                imbalance_ratio=exp["imbalance"],
                seeds=exp["seeds"],
                methods=exp["methods"],
                num_classes=exp["num_classes"],
                dataloader=exp["loader"],
                epochs=exp["epochs"],
            )

        df = self.save_final_results()

        elapsed = time.time() - self.start_time
        print(f"\n{'=' * 70}")
        print(f"ALL EXPERIMENTS COMPLETED in {elapsed / 3600:.2f} hours!")
        print(f"{'=' * 70}")
        return df


if __name__ == "__main__":
    config = Config()
    runner = OptimizedExperimentRunner(
        config,
        resume_csv="./results/results_intermediate_20261209_180210.csv"
    )
    results_df = runner.run_all()


    if results_df is not None:
        print("\n" + "=" * 70)
        print("SUMMARY OF TEST RESULTS (MEAN OVER 5 SEEDS)")
        print("=" * 70)
        summary = results_df.groupby(["arch", "dataset", "regime", "method"])[
            ["test_acc", "test_f1", "effective_rank", "R_hat"]
        ].mean()
        print(summary.round(4).to_string())