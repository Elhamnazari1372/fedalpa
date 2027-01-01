"""Selection of high-discrepancy layers and interval assignment."""

from __future__ import annotations

from collections.abc import Sequence


def select_high_discrepancy(
    discrepancies: Sequence[float], sizes: Sequence[int], slowable: Sequence[bool] | None = None
) -> list[bool]:
    """FedALPA's rule (Eqs. 3-6): mark the layers of the high-discrepancy set.

    Layers are sorted by discrepancy in ascending order. With the cumulative
    discrepancy ratio delta_l (Eq. 3) and the cumulative size ratio lambda_l
    (Eq. 4), a layer is high-discrepancy when ``delta_l >= 1 - lambda_l``.
    Because delta never decreases and 1 - lambda strictly decreases, the
    high-discrepancy set is a suffix of the sorted order and always contains
    the layer with the largest discrepancy. This matches the worked example of
    Sec. 3.3.

    Args:
        discrepancies: per-parameter discrepancy of each layer.
        sizes: number of parameters of each layer.
        slowable: optional flags; a layer whose flag is False is always marked.

    Returns:
        One flag per layer, in input order. If every discrepancy is zero, all
        layers are marked.
    """
    if len(discrepancies) != len(sizes):
        raise ValueError("discrepancies and sizes must have the same length")
    n = len(sizes)
    weighted = [d * s for d, s in zip(discrepancies, sizes)]
    total_w, total_s = sum(weighted), sum(sizes)
    if total_w <= 0:
        return [True] * n
    order = sorted(range(n), key=lambda i: discrepancies[i])
    flags = [False] * n
    cum_w = cum_s = 0.0
    for i in order:
        cum_w += weighted[i]
        cum_s += sizes[i]
        flags[i] = cum_w / total_w >= 1.0 - cum_s / total_s
    if slowable is not None:
        flags = [f or not ok for f, ok in zip(flags, slowable)]
    return flags


def select_high_discrepancy_fedlama(
    discrepancies: Sequence[float], sizes: Sequence[int], slowable: Sequence[bool] | None = None
) -> list[bool]:
    """FedLAMA's rule, as in the FedLAMA reference implementation.

    Only ``slowable`` layers are candidates for the slow set; the others are
    always high-discrepancy. Candidates are taken in ascending order of
    discrepancy and added to the slow set until ``delta_l > 1 - lambda_l``; the
    layer that crosses the threshold is still added. delta_l is normalised by
    the total discrepancy of all layers, lambda_l by the total size of the
    candidates.

    Returns:
        One flag per layer (True = high-discrepancy), in input order.
    """
    n = len(sizes)
    if len(discrepancies) != n:
        raise ValueError("discrepancies and sizes must have the same length")
    slowable = [True] * n if slowable is None else list(slowable)
    weighted = [d * s for d, s in zip(discrepancies, sizes)]
    total_w = sum(weighted)
    total_s = sum(s for s, ok in zip(sizes, slowable) if ok)
    flags = [True] * n
    if total_w <= 0 or total_s <= 0:
        return flags
    cum_w = cum_s = 0.0
    for i in sorted((i for i in range(n) if slowable[i]), key=lambda i: discrepancies[i]):
        cum_w += weighted[i]
        cum_s += sizes[i]
        flags[i] = False
        if 1.0 - cum_s / total_s < cum_w / total_w:
            break
    return flags


def assign_intervals(high: Sequence[bool], fast: int, slow: int) -> list[int]:
    """Two-level interval assignment (Eq. 6): ``fast`` for high-discrepancy layers, ``slow`` otherwise."""
    return [fast if h else slow for h in high]
