"""Partitioning of a tensor's coordinates into disjoint subsets (Eq. 7)."""

from __future__ import annotations

import torch


class CoordinatePartition:
    """Splits the ``numel`` coordinates of a flattened tensor into ``k`` disjoint,
    near-equal subsets whose union is the whole tensor.

    Subset sizes differ by at most one. With ``k > numel`` some subsets are empty.

    Args:
        numel: number of coordinates.
        k: number of subsets (the layer's aggregation interval).
        mode: ``"random"`` assigns coordinates to subsets by a random permutation,
            ``"contiguous"`` uses consecutive blocks of the flattened tensor.
        generator: random generator for ``"random"`` mode.
        device: device of the index tensors.
    """

    def __init__(
        self,
        numel: int,
        k: int,
        mode: str = "random",
        generator: torch.Generator | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        if k < 1:
            raise ValueError("k must be >= 1")
        self.numel, self.k, self.mode = numel, k, mode
        if mode == "random":
            perm = torch.randperm(numel, generator=generator)
        elif mode == "contiguous":
            perm = torch.arange(numel)
        else:
            raise ValueError(f"unknown partition mode {mode!r}")
        self._perm = perm.to(device)
        base, extra = divmod(numel, k)
        self._bounds = [0]
        for r in range(k):
            self._bounds.append(self._bounds[-1] + base + (1 if r < extra else 0))

    def subset(self, r: int) -> torch.Tensor:
        """Flat indices of subset ``r`` (taken modulo ``k``)."""
        r %= self.k
        return self._perm[self._bounds[r] : self._bounds[r + 1]]

    def __len__(self) -> int:
        return self.k
