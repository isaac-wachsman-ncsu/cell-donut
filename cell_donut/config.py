"""Public configuration, importable without the optional PyTorch dependency."""

from dataclasses import dataclass

from .cycle import CycleConfig
from .data import PreprocessConfig
from .topology import TopologyConfig
from .transport import TransportConfig

__all__ = [
    "PreprocessConfig",
    "TopologyConfig",
    "CycleConfig",
    "TransportConfig",
    "TrainingConfig",
]


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 0
    init_epochs: int = 50
    hidden: int = 32
    learning_rate: float = 1e-3
    steps: int = 32
    batch_size: int = 32
    sinkhorn_reg: float = 0.05
    sinkhorn_iterations: int = 60
    kinetic_weight: float = 1e-4
    stationarity_weight: float = 1.0
    alignment_weight: float = 0.1
    cycle_weight: float = 1.0
    flux_weight: float = 10.0
    anchor_weight: float = 1.0
    device: str = "cpu"
