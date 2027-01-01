"""Layer-wise discrepancy estimation from (partial) client uploads."""

from __future__ import annotations


class DiscrepancyTracker:
    """Per-parameter mean squared deviation of client uploads, per layer.

    Each upload adds the squared deviation of the uploaded coordinates and the
    number of coordinates. Observations are pooled over a scheduling window and
    then reset. A layer that is not observed in a window keeps its previous
    estimate.
    """

    def __init__(self, num_layers: int) -> None:
        self._sq = [0.0] * num_layers
        self._count = [0] * num_layers
        self.estimate: list[float | None] = [None] * num_layers

    def observe(self, layer: int, sq_dev, count: int) -> None:
        """Add a squared deviation (float or 0-d tensor) over ``count`` coordinates."""
        self._sq[layer] = self._sq[layer] + sq_dev
        self._count[layer] += count

    def close_window(self) -> list[float | None]:
        """Fold the window's observations into the estimates and start a new window."""
        for i, c in enumerate(self._count):
            if c > 0:
                self.estimate[i] = float(self._sq[i]) / c
            self._sq[i], self._count[i] = 0.0, 0
        return list(self.estimate)
