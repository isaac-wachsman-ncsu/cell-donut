"""Static entropic graph transport with explicit displacement-to-time conversion."""

import warnings
from dataclasses import dataclass

import numpy as np

from .cycle import TAU


@dataclass(frozen=True)
class TransportConfig:
    regularization: float = 0.2
    angle_weight: float = 1.0
    max_angle: float = 0.8
    barrier: float = 50.0
    iterations: int = 5000
    time_step: float | None = None


@dataclass
class TransportResult:
    plan: np.ndarray
    displacement: np.ndarray
    velocity: np.ndarray
    time_step: float
    diagnostics: dict


def initialize_transport(X, theta, distances, cycle, config=TransportConfig()):
    import ot

    c = config
    if (
        c.regularization <= 0
        or c.angle_weight <= 0
        or not 0 < c.max_angle < np.pi
        or c.iterations < 1
        or c.barrier <= 0
        or (c.time_step is not None and c.time_step <= 0)
    ):
        raise ValueError("Invalid transport parameters; max_angle must be in (0, pi).")
    step = np.mod(cycle.config.orientation * (theta[None, :] - theta[:, None]), TAU)
    phi = np.full(step.shape, c.barrier)
    inside = (step > 0) & (step < c.max_angle)
    s = step[inside]
    phi[inside] = np.minimum(
        c.max_angle**2 / (4 * s * (c.max_angle - s)) - 1, c.barrier
    )
    # Both marginals describe the same empirical sampling distribution.
    mass = np.full(len(X), 1 / len(X))
    plan = ot.sinkhorn(
        mass,
        mass,
        distances + c.angle_weight * phi,
        reg=c.regularization,
        method="sinkhorn_log",
        numItermax=c.iterations,
        stopThr=1e-8,
        warn=False,
    )
    residual = float(
        max(np.max(abs(plan.sum(0) - mass)), np.max(abs(plan.sum(1) - mass)))
    )
    if not np.isfinite(plan).all() or residual > 1e-3 / len(X):
        raise ValueError(
            f"Graph Sinkhorn did not converge (marginal residual {residual:.3g}); increase iterations/reg or max_angle."
        )
    forward_mass = float(np.sum(plan[inside]))
    if forward_mass < 0.9:
        warnings.warn(
            f"Only {forward_mass:.1%} of transport mass takes allowed forward steps; inspect max_angle and regularization.",
            UserWarning,
        )
    normalized = plan / plan.sum(1, keepdims=True)
    displacement = normalized @ X - X
    probability = cycle.time_coordinate(theta)
    mass_step = np.mod(
        cycle.config.orientation * (probability[None, :] - probability[:, None]), 1
    )
    mean_step = float(np.sum(plan * mass_step))
    dt = (
        float(c.time_step)
        if c.time_step is not None
        else cycle.config.period * mean_step
    )
    if dt <= 1e-8 * cycle.config.period:
        raise ValueError(
            "Transport is effectively stationary; increase max_angle/angle_weight."
        )
    return TransportResult(
        plan,
        displacement,
        displacement / dt,
        dt,
        {
            "marginal_residual": residual,
            "forward_mass": forward_mass,
            "mean_mass_step": mean_step,
            "mean_forward_angle": float(np.sum(plan * step)),
        },
    )
