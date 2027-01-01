"""FedAvg, PMA, FedLAMA and FedALPA as configurations of one server.

Every preset returns a :class:`~fedalpa.server.LayerwisePartialServer`. Any
keyword argument overrides a preset default.

| preset  | coordinates sent            | intervals (events) | adaptive | call ``aggregate`` every |
|---------|-----------------------------|--------------------|----------|--------------------------|
| fedavg  | whole model                 | 1                  | no       | round                    |
| pma     | 1/tau of every layer        | tau                | no       | local step               |
| fedlama | whole layers when due       | {1, phi}           | yes      | tau' local steps         |
| fedalpa | 1/tau_l of every layer      | {1, phi}           | yes      | tau' local steps         |

For FedLAMA and FedALPA, phi events (phi * tau' local steps) make one
client-sampling round, and intervals are re-assigned once per round.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from torch import nn

from .server import LayerwisePartialServer


def kernels_only(model: nn.Module) -> Callable[[str], bool]:
    """Predicate that is True for weight tensors with more than one dimension
    (convolution and linear kernels) and False for biases and normalisation
    parameters."""
    state = model.state_dict()
    return lambda name: state[name].dim() > 1


def _make(model: nn.Module, defaults: dict[str, Any], kw: dict[str, Any]) -> LayerwisePartialServer:
    return LayerwisePartialServer(model, **{**defaults, **kw})


def _layerwise_defaults(model: nn.Module, phi: int) -> dict[str, Any]:
    return dict(
        fast_interval=1,
        slow_interval=phi,
        adaptive=True,
        schedule_every=phi,
        schedule_after=6,
        discrepancy_per_interval=True,
        grouping="tensor",
        slowable=kernels_only(model),
    )


def fedavg(model: nn.Module, **kw: Any) -> LayerwisePartialServer:
    """FedAvg: the whole model in every event."""
    return _make(model, dict(fast_interval=1, slow_interval=1, partial=False, adaptive=False), kw)


def pma(model: nn.Module, tau: int, **kw: Any) -> LayerwisePartialServer:
    """Partial Model Averaging: every layer sends 1/tau of its coordinates in
    every event, cycling through tau disjoint subsets, so the whole model is
    averaged once every tau events."""
    return _make(model, dict(fast_interval=tau, slow_interval=tau, partial=True, adaptive=False), kw)


def fedlama(model: nn.Module, phi: int = 4, **kw: Any) -> LayerwisePartialServer:
    """FedLAMA: each layer is averaged whole, in every event (fast) or every phi
    events (slow).

    Layer discrepancy is measured around the clients' mean and divided by the
    layer's interval. The slow set is chosen with FedLAMA's rule
    (:func:`~fedalpa.scheduling.select_high_discrepancy_fedlama`).
    """
    defaults = _layerwise_defaults(model, phi)
    defaults.update(partial=False, discrepancy_ref="mean", selection="fedlama")
    return _make(model, defaults, kw)


def fedalpa(model: nn.Module, phi: int = 4, **kw: Any) -> LayerwisePartialServer:
    """FedALPA: high-discrepancy layers are averaged in every event; every other
    layer sends 1/phi of its coordinates per event, so each of its coordinates
    is averaged once per round.

    Layer discrepancy is measured against the global model the clients started
    from and divided by the layer's interval. The fast set is chosen with
    FedALPA's rule (:func:`~fedalpa.scheduling.select_high_discrepancy`).
    """
    defaults = _layerwise_defaults(model, phi)
    defaults.update(partial=True, discrepancy_ref="start", selection="fedalpa")
    return _make(model, defaults, kw)


PRESETS = {
    "fedavg": fedavg,
    "pma": pma,
    "fedlama": fedlama,
    "fedalpa": fedalpa,
}
