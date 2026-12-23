"""Spectral topology, circular coordinates, and cyclic velocity inference.

Start with CellDonut().fit(X). Input normalization must be declared explicitly;
see docs/api.md. Neural training is optional and requires cell-donut[train].
"""

from .config import (
    CycleConfig,
    PreprocessConfig,
    TopologyConfig,
    TrainingConfig,
    TransportConfig,
)
from .datasets import synthetic_cycle
from .pipeline import CellDonut, CycleResult, PipelineConfig
from .topology import compute_persistence, fit_topology, spectral_resistance

__version__ = "0.2.1"
__all__ = [
    "CellDonut",
    "compute_persistence",
    "PipelineConfig",
    "CycleResult",
    "PreprocessConfig",
    "TopologyConfig",
    "CycleConfig",
    "TransportConfig",
    "TrainingConfig",
    "fit_topology",
    "spectral_resistance",
    "synthetic_cycle",
]
