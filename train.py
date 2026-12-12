import os
import glob
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import accuracy_score, f1_score
from typing import Dict, Any, Tuple, Optional


def set_seed(seed: int) -> None:
    """Fix all random seeds for strict reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class Trainer:
    """Fast AMP-enabled trainer for CIFAR-10/100 embedding regularization experiments."""

    def __init__(
        self,
        model: nn.Module,
        loss_fn: nn.Module,
        config: Dict[str, Any],
        save_dir: str = "./checkpoints",
    ):
        self.model = model
        self.loss_fn = loss_fn
        self.config = config
        self.save_dir = save_dir
        self.device = config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        self.use_amp = self.device == "cuda" and torch.cuda.is_bf16_supported()

        self.optimizer = optim.SGD(
            self.model.parameters(),
            lr=config.get("learning_rate", 0.1),
            momentum=config.get("momentum", 0.9),
            weight_decay=config.get("weight_decay", 5e-4),
        )

        self.scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=config.get("epochs", 200),
            eta_min=config.get("eta_min", 1e-5),
        )

        self.best_val_f1: float = -1.0
        self.best_checkpoint_path: Optional[str] = None
        self.history: Dict[str, list] = {
            "train_loss": [],
            "val_loss": [],
            "val_acc": [],
            "val_f1": [],
        }

        os.makedirs(self.save_dir, exist_ok=True)

    def train_epoch(self, train_loader) -> Tuple[float, Dict[str, float]]:
        """Train model for a single epoch using bfloat16 mixed precision."""
        self.model.train()
        total_loss = 0.0
        last_loss_dict: Dict[str, float] = {}

        for data, labels in train_loader:
            if data.device.type != self.device:
                data = data.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp):
                embeddings, logits = self.model(data)
                loss, last_loss_dict = self.loss_fn(embeddings.float(), labels, logits.float())

            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / max(1, len(train_loader))
        return avg_loss, last_loss_dict

    def evaluate(self, loader) -> Tuple[float, float, float]:
        """Evaluate model on validation or test loader."""
        self.model.eval()
        all_preds = []
        all_labels = []
        total_loss = 0.0

        with torch.no_grad():
            for data, labels in loader:
                if data.device.type != self.device:
                    data = data.to(self.device, non_blocking=True)
                    labels = labels.to(self.device, non_blocking=True)

                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_amp):
                    embeddings, logits = self.model(data)
                    loss, _ = self.loss_fn(embeddings.float(), labels, logits.float())

                total_loss += loss.item()
                preds = torch.argmax(logits, dim=1)
                all_preds.append(preds.cpu().numpy())
                all_labels.append(labels.cpu().numpy())

        avg_loss = total_loss / max(1, len(loader))
        y_true = np.concatenate(all_labels, axis=0)
        y_pred = np.concatenate(all_preds, axis=0)

        acc = float(accuracy_score(y_true, y_pred))
        f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

        return avg_loss, acc, f1

    def validate(self, val_loader) -> Tuple[float, float, float]:
        """Alias for evaluate() to preserve backward compatibility."""
        return self.evaluate(val_loader)

    def train(self, train_loader, val_loader, epochs: int) -> None:
        """Full training loop with epoch-level warmup and checkpointing."""
        for epoch in range(1, epochs + 1):
            train_loss, loss_dict = self.train_epoch(train_loader)
            val_loss, val_acc, val_f1 = self.evaluate(val_loader)

            # Step LR scheduler and regularization warmup strictly ONCE per epoch
            self.scheduler.step()
            if hasattr(self.loss_fn, "step"):
                self.loss_fn.step()

            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            self.history["val_acc"].append(val_acc)
            self.history["val_f1"].append(val_f1)

            if epoch % 50 == 0 or epoch == 1:
                lambda_u_str = f", λ_u: {loss_dict['lambda_u']:.4f}" if "lambda_u" in loss_dict else ""
                print(
                    f"Epoch {epoch:03d}/{epochs:03d} | "
                    f"Train Loss: {train_loss:.4f} | "
                    f"Val Loss: {val_loss:.4f} | "
                    f"Val Acc: {val_acc:.4f} | "
                    f"Val F1: {val_f1:.4f}{lambda_u_str}"
                )

            if val_f1 > self.best_val_f1:
                self.best_val_f1 = val_f1
                new_ckpt = self.save_checkpoint(epoch, val_f1)
                if (
                    self.best_checkpoint_path
                    and os.path.exists(self.best_checkpoint_path)
                    and self.best_checkpoint_path != new_ckpt
                ):
                    os.remove(self.best_checkpoint_path)
                self.best_checkpoint_path = new_ckpt

    def save_checkpoint(self, epoch: int, val_f1: float) -> str:
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "val_f1": val_f1,
            "history": self.history,
            "config": self.config,
        }
        path = os.path.join(self.save_dir, f"best_model_epoch_{epoch}_f1_{val_f1:.4f}.pth")
        torch.save(checkpoint, path)
        return path

    def load_checkpoint(self, checkpoint_path: str) -> Optional[int]:
        if not checkpoint_path or not os.path.exists(checkpoint_path):
            print(f"Warning: Checkpoint {checkpoint_path} not found.")
            return None

        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.best_val_f1 = checkpoint.get("val_f1", self.best_val_f1)
        self.history = checkpoint.get("history", self.history)
        return checkpoint.get("epoch")

    def get_best_checkpoint(self) -> Optional[str]:
        return self.get_best_checkpoint_path()

    def get_best_checkpoint_path(self) -> Optional[str]:
        if self.best_checkpoint_path and os.path.exists(self.best_checkpoint_path):
            return self.best_checkpoint_path

        checkpoint_files = glob.glob(os.path.join(self.save_dir, "best_model_*.pth"))
        if checkpoint_files:
            def extract_f1(path: str) -> float:
                try:
                    return float(path.split("f1_")[-1].replace(".pth", ""))
                except ValueError:
                    return -1.0

            return max(checkpoint_files, key=extract_f1)

        return None
