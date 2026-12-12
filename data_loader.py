import os
from typing import Tuple, List, Dict
import numpy as np
import torch
import torchvision
from torch.utils.data import Dataset, Subset
from sklearn.model_selection import train_test_split


class FastGPUDataset(Dataset):
    """In-memory GPU tensor dataset with vectorized batch augmentations for CIFAR."""

    def __init__(
        self,
        images: torch.Tensor,
        targets: List[int],
        mean: Tuple[float, float, float],
        std: Tuple[float, float, float],
        augment: bool = False,
        device: str = "cuda",
    ):
        self.device = device if torch.cuda.is_available() else "cpu"
        # Store images as uint8 [N, 3, 32, 32] in VRAM (~150 MB for full CIFAR)
        self.images = images.to(self.device, non_blocking=True)
        self.targets = torch.tensor(targets, dtype=torch.long, device=self.device)
        self.augment = augment

        self.mean = torch.tensor(mean, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device=self.device).view(1, 3, 1, 1)

    def __len__(self) -> int:
        return self.images.size(0)

    def __getitem__(self, idx):
        # Supports both single index and batch tensor indexing
        imgs = self.images[idx].float().div_(255.0)
        lbls = self.targets[idx]

        if imgs.dim() == 3:
            imgs = imgs.unsqueeze(0)
            squeeze = True
        else:
            squeeze = False

        if self.augment:
            b, c, h, w = imgs.shape
            # Vectorized RandomHorizontalFlip
            flip_mask = torch.rand(b, 1, 1, 1, device=self.device) < 0.5
            imgs = torch.where(flip_mask, imgs.flip(-1), imgs)

            # Vectorized RandomCrop(32, padding=4)
            padded = torch.nn.functional.pad(imgs, (4, 4, 4, 4), mode="constant", value=0.0)
            top = torch.randint(0, 9, (b,), device=self.device)
            left = torch.randint(0, 9, (b,), device=self.device)

            rows = top.unsqueeze(1) + torch.arange(h, device=self.device).unsqueeze(0)
            cols = left.unsqueeze(1) + torch.arange(w, device=self.device).unsqueeze(0)
            batch_idx = torch.arange(b, device=self.device).view(b, 1, 1)
            imgs = padded[batch_idx, :, rows.unsqueeze(2), cols.unsqueeze(1)].permute(0, 3, 1, 2)

        imgs = (imgs - self.mean) / self.std
        if squeeze:
            imgs = imgs.squeeze(0)
        return imgs, lbls


class FastBatchLoader:
    """Zero-overhead GPU batch iterator mimicking PyTorch DataLoader."""

    def __init__(self, dataset: FastGPUDataset, batch_size: int = 128, shuffle: bool = True):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __len__(self) -> int:
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n = len(self.dataset)
        if self.shuffle:
            perm = torch.randperm(n, device=self.dataset.device)
        else:
            perm = torch.arange(n, device=self.dataset.device)

        for start in range(0, n, self.batch_size):
            batch_indices = perm[start : start + self.batch_size]
            yield self.dataset[batch_indices]


class CIFAR10DataLoader:
    """Fast GPU-cached CIFAR-10 data loader with controlled stress regimes."""

    def __init__(self, data_root: str, batch_size: int = 128, num_workers: int = 0):
        self.data_root = data_root
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.mean = (0.4914, 0.4822, 0.4465)
        self.std = (0.2023, 0.1994, 0.2010)
        self._cached_data = None

    def _download_raw(self):
        train_raw = torchvision.datasets.CIFAR10(root=self.data_root, train=True, download=True)
        test_raw = torchvision.datasets.CIFAR10(root=self.data_root, train=False, download=True)
        return train_raw, test_raw

    def load_full_data(self) -> Tuple[Dataset, Dataset]:
        """Load and cache full CIFAR-10 tensors on GPU."""
        if self._cached_data is not None:
            return self._cached_data

        train_raw, test_raw = self._download_raw()
        train_imgs = torch.from_numpy(train_raw.data).permute(0, 3, 1, 2).contiguous()
        test_imgs = torch.from_numpy(test_raw.data).permute(0, 3, 1, 2).contiguous()

        train_set = FastGPUDataset(
            train_imgs, list(train_raw.targets), self.mean, self.std, augment=True, device=self.device
        )
        test_set = FastGPUDataset(
            test_imgs, list(test_raw.targets), self.mean, self.std, augment=False, device=self.device
        )
        self._cached_data = (train_set, test_set)
        return self._cached_data

    def create_validation_split(self, train_set: FastGPUDataset, val_size: int = 5000) -> Tuple[Subset, Subset]:
        """Create stratified validation split without augmentations on val."""
        labels = train_set.targets.cpu().tolist()
        train_indices, val_indices = train_test_split(
            range(len(train_set)),
            test_size=val_size,
            stratify=labels,
            random_state=42,
        )

        # Share underlying GPU image tensor without copying memory, with augment=False for val
        val_base = FastGPUDataset(
            train_set.images, labels, self.mean, self.std, augment=False, device=self.device
        )
        return Subset(train_set, train_indices), Subset(val_base, val_indices)

    def create_label_scarcity_split(self, train_subset: Subset, fraction: float, seed: int) -> Subset:
        """Create stratified subset with reduced training labels (works for any number of classes)."""
        indices = train_subset.indices
        all_labels = train_subset.dataset.targets.cpu().numpy()
        labels = all_labels[indices]
        unique_classes = sorted(list(set(labels.tolist())))

        rng = np.random.RandomState(seed)
        selected_indices = []
        for class_id in unique_classes:
            class_indices = np.where(labels == class_id)[0]
            num_class_samples = max(1, int(len(class_indices) * fraction))
            chosen = rng.choice(class_indices, num_class_samples, replace=False)
            selected_indices.extend(chosen.tolist())

        original_indices = [indices[i] for i in selected_indices]
        return Subset(train_subset.dataset, original_indices)

    def create_long_tailed_split(self, train_subset: Subset, imbalance_ratio: int, seed: int) -> Subset:
        """Create long-tailed distribution for class imbalance experiments (fast O(N) version)."""
        indices = train_subset.indices
        all_labels = train_subset.dataset.targets.cpu().numpy()
        labels = all_labels[indices].tolist()

        class_counts = {}
        for label in labels:
            class_counts[label] = class_counts.get(label, 0) + 1

        C = len(class_counts)
        classes = list(range(C))
        rng = np.random.RandomState(seed)
        rng.shuffle(classes)

        n_max = max(class_counts.values())
        target_counts = {
            c: int(n_max * (imbalance_ratio ** (-classes.index(c) / (C - 1))))
            for c in range(C)
        }

        selected_indices = []
        selected_per_class = {c: 0 for c in range(C)}
        for idx, label in zip(indices, labels):
            if selected_per_class[label] < target_counts[label]:
                selected_indices.append(idx)
                selected_per_class[label] += 1

        return Subset(train_subset.dataset, selected_indices)

    @staticmethod
    def get_class_counts(train_dataset: Subset, num_classes: int) -> List[int]:
        """Return list of sample counts per class for Long-Tail baselines."""
        all_labels = train_dataset.dataset.targets.cpu().numpy()
        labels = all_labels[train_dataset.indices]
        counts = np.bincount(labels, minlength=num_classes).tolist()
        return counts

    def _subset_to_gpu_dataset(self, subset: Subset) -> FastGPUDataset:
        base: FastGPUDataset = subset.dataset
        idx = torch.tensor(subset.indices, dtype=torch.long, device=base.device)
        sub_imgs = base.images[idx]
        sub_lbls = base.targets[idx].cpu().tolist()
        return FastGPUDataset(
            sub_imgs, sub_lbls, self.mean, self.std, augment=base.augment, device=base.device
        )

    def get_dataloaders(
        self, train_dataset: Subset, val_dataset: Subset, test_dataset: FastGPUDataset
    ) -> Dict[str, FastBatchLoader]:
        """Create zero-overhead GPU batch loaders."""
        train_gpu = self._subset_to_gpu_dataset(train_dataset)
        val_gpu = self._subset_to_gpu_dataset(val_dataset)

        return {
            "train": FastBatchLoader(train_gpu, batch_size=self.batch_size, shuffle=True),
            "val": FastBatchLoader(val_gpu, batch_size=self.batch_size, shuffle=False),
            "test": FastBatchLoader(test_dataset, batch_size=self.batch_size, shuffle=False),
        }


class CIFAR100DataLoader(CIFAR10DataLoader):
    """Fast GPU-cached CIFAR-100 data loader."""

    def __init__(self, data_root: str, batch_size: int = 128, num_workers: int = 0):
        super().__init__(data_root, batch_size, num_workers)
        self.mean = (0.5071, 0.4867, 0.4408)
        self.std = (0.2675, 0.2565, 0.2761)

    def _download_raw(self):
        train_raw = torchvision.datasets.CIFAR100(root=self.data_root, train=True, download=True)
        test_raw = torchvision.datasets.CIFAR100(root=self.data_root, train=False, download=True)
        return train_raw, test_raw
