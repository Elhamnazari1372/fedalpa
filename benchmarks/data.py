"""Datasets kept on the GPU, with GPU-side augmentation, and federated partitions."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

CIFAR_STATS = {
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    "cifar100": ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
}


# ------------------------------------------------------------------ partitions
def dirichlet_partition(
    labels: np.ndarray, num_clients: int, alpha: float, seed: int = 0, min_size: int = 10
) -> list[np.ndarray]:
    """Label-skew Dirichlet split (Hsu et al., 2019).

    For every class, client proportions are drawn from Dir(alpha) and that
    class's samples are divided accordingly. Client sizes come out unbalanced.
    The draw is repeated until every client has at least ``min_size`` samples.
    """
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    for _ in range(1000):
        buckets: list[list[int]] = [[] for _ in range(num_clients)]
        for c in classes:
            idx = rng.permutation(np.flatnonzero(labels == c))
            p = rng.dirichlet(alpha * np.ones(num_clients))
            cuts = (np.cumsum(p) * len(idx)).astype(int)[:-1]
            for k, part in enumerate(np.split(idx, cuts)):
                buckets[k].extend(part.tolist())
        if min(len(b) for b in buckets) >= min_size:
            return [rng.permutation(np.array(b, dtype=np.int64)) for b in buckets]
    raise RuntimeError("could not satisfy min_size; lower it or raise alpha")


def pathological_partition(
    labels: np.ndarray, num_clients: int, classes_per_client: int = 2, seed: int = 0
) -> list[np.ndarray]:
    """Each client gets samples from ``classes_per_client`` classes (McMahan et al., 2017):
    sort by label, cut into ``num_clients * classes_per_client`` shards, deal shards out."""
    rng = np.random.default_rng(seed)
    order = np.argsort(labels, kind="stable")
    shards = np.array_split(order, num_clients * classes_per_client)
    perm = rng.permutation(len(shards))
    return [
        np.concatenate([shards[s] for s in perm[k * classes_per_client : (k + 1) * classes_per_client]])
        for k in range(num_clients)
    ]


def load_or_make_partition(cache: Path, make) -> list[np.ndarray]:
    """Load a partition from ``cache``, or make it and save it there, so that every
    method and every rerun use the same split."""
    if cache.exists():
        z = np.load(cache)
        return [z[f"c{i}"] for i in range(len(z.files))]
    parts = make()
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **{f"c{i}": p for i, p in enumerate(parts)})
    return parts


# --------------------------------------------------------------------- dataset
class GPUImageDataset:
    """An image dataset held on the GPU as uint8, with random-crop (padding 4) and
    horizontal-flip augmentation done in batches on the GPU."""

    def __init__(self, x_uint8: torch.Tensor, y: torch.Tensor, mean, std, device, augment: bool):
        self.device = device
        self.augment = augment
        self.n = len(y)
        self.y = y.to(device)
        self.size = x_uint8.shape[-1]
        x = x_uint8.to(device)
        self.x = torch.nn.functional.pad(x, (4, 4, 4, 4)) if augment else x
        self.mean = torch.tensor(mean, device=device).view(1, -1, 1, 1)
        self.std = torch.tensor(std, device=device).view(1, -1, 1, 1)

    def batch(self, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.x[idx]
        if self.augment:
            b, s = len(idx), self.size
            ox = torch.randint(0, 9, (b,), device=self.device)
            oy = torch.randint(0, 9, (b,), device=self.device)
            ar = torch.arange(s, device=self.device)
            rows = (oy[:, None] + ar)[:, None, :, None]
            cols = (ox[:, None] + ar)[:, None, None, :]
            x = x[torch.arange(b, device=self.device)[:, None, None, None],
                  torch.arange(x.shape[1], device=self.device)[None, :, None, None], rows, cols]
            flip = torch.rand(b, device=self.device) < 0.5
            x = torch.where(flip[:, None, None, None], x.flip(-1), x)
        x = (x.float() / 255.0 - self.mean) / self.std
        return x, self.y[idx]


def load_cifar(name: str, root: str | Path, device, augment: bool = True) -> tuple[GPUImageDataset, GPUImageDataset, np.ndarray]:
    """Returns (train set with augmentation, test set, train labels)."""
    from torchvision import datasets

    cls = {"cifar10": datasets.CIFAR10, "cifar100": datasets.CIFAR100}[name]
    tr, te = cls(root, train=True, download=True), cls(root, train=False, download=True)
    mean, std = CIFAR_STATS[name]

    def to_t(ds):
        return torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous(), torch.tensor(ds.targets)

    xtr, ytr = to_t(tr)
    xte, yte = to_t(te)
    return (
        GPUImageDataset(xtr, ytr, mean, std, device, augment=augment),
        GPUImageDataset(xte, yte, mean, std, device, augment=False),
        ytr.numpy(),
    )


class ClientSampler:
    """Cycles through a client's samples in reshuffled epochs, returning index batches.

    Batches always have ``batch_size`` samples (CUDA-graph training needs a fixed
    shape). A client with fewer samples than that draws its batch with replacement.
    """

    def __init__(self, indices: np.ndarray, batch_size: int, device, generator: torch.Generator):
        self.idx = torch.as_tensor(indices, device=device)
        self.bs = batch_size
        self.gen = generator
        self._perm, self._pos = None, 0

    def next(self) -> torch.Tensor:
        if len(self.idx) < self.bs:
            return self.idx[torch.randint(len(self.idx), (self.bs,), generator=self.gen).to(self.idx.device)]
        if self._perm is None or self._pos + self.bs > len(self.idx):
            self._perm = self.idx[torch.randperm(len(self.idx), generator=self.gen).to(self.idx.device)]
            self._pos = 0
        out = self._perm[self._pos : self._pos + self.bs]
        self._pos += self.bs
        return out
