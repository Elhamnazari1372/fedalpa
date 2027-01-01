"""FedALPA: federated learning via adaptive layer-wise partial aggregation."""

from .layers import Layer, group_parameters
from .partition import CoordinatePartition
from .presets import PRESETS, fedalpa, fedavg, fedlama, kernels_only, pma
from .scheduling import assign_intervals, select_high_discrepancy, select_high_discrepancy_fedlama
from .server import CommCounter, LayerwisePartialServer, SyncPlan

__all__ = [
    "CommCounter",
    "CoordinatePartition",
    "Layer",
    "LayerwisePartialServer",
    "PRESETS",
    "SyncPlan",
    "assign_intervals",
    "fedalpa",
    "fedavg",
    "fedlama",
    "group_parameters",
    "kernels_only",
    "pma",
    "select_high_discrepancy",
    "select_high_discrepancy_fedlama",
]
__version__ = "0.1.0"
