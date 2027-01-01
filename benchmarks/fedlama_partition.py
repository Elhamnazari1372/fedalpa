"""Convert the CIFAR-10 client partition of the FedLAMA reference implementation
to torchvision indices.

The FedLAMA repository (https://github.com/LMLS-Lab/FedLAMA) ships 128 client
index files, ``partitions/cifar10_<i>.txt``, that index the CIFAR-10 training set
in TensorFlow Datasets order. This script matches every TFDS image to the
identical torchvision image and writes the same clients as torchvision indices.
Reading the TFDS order needs ``tensorflow-datasets`` (and ``tensorflow``); they
are needed only for this step.

    git clone https://github.com/LMLS-Lab/FedLAMA
    pip install tensorflow-cpu tensorflow-datasets
    python -m benchmarks.fedlama_partition --fedlama-dir FedLAMA
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np


def tfds_cifar10_train() -> tuple[np.ndarray, np.ndarray]:
    """CIFAR-10 training images (N, 32, 32, 3) and labels in TFDS order."""
    import tensorflow_datasets as tfds

    d = tfds.as_numpy(tfds.load(name="cifar10", split="train", batch_size=-1))
    return d["image"], d["label"]


def tfds_to_torchvision(tfds_images: np.ndarray, tfds_labels: np.ndarray,
                        tv_images: np.ndarray, tv_labels: np.ndarray) -> np.ndarray:
    """``perm[i]`` is the torchvision index of TFDS image ``i``."""
    where = {hashlib.md5(img.tobytes()).hexdigest(): i for i, img in enumerate(tv_images)}
    perm = np.array([where.get(hashlib.md5(img.tobytes()).hexdigest(), -1) for img in tfds_images])
    if (perm < 0).any() or np.unique(perm).size != len(perm):
        raise ValueError("TFDS and torchvision training images do not match one to one")
    if not (tv_labels[perm] == tfds_labels).all():
        raise ValueError("labels differ between matched images")
    return perm


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--fedlama-dir", required=True, help="clone of github.com/LMLS-Lab/FedLAMA")
    ap.add_argument("--data-root", default="data", help="torchvision CIFAR-10 root")
    ap.add_argument("--out", default="data/partitions/cifar10_fedlama.npz")
    ap.add_argument("--num-clients", type=int, default=128)
    args = ap.parse_args(argv)

    from torchvision import datasets

    tv = datasets.CIFAR10(args.data_root, train=True, download=True)
    perm = tfds_to_torchvision(*tfds_cifar10_train(), tv.data, np.array(tv.targets))
    pdir = Path(args.fedlama_dir) / "partitions"
    parts = [perm[np.loadtxt(pdir / f"cifar10_{i}.txt", dtype=np.int64, ndmin=1)]
             for i in range(args.num_clients)]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **{f"c{i}": p for i, p in enumerate(parts)})
    print(f"wrote {out}: {len(parts)} clients, {sum(len(p) for p in parts)} samples")


if __name__ == "__main__":
    main()
