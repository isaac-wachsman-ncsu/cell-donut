"""Periodic curve and constant-speed or density-derived cyclic velocity."""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

TAU = 2 * np.pi


def wrap(x):
    return (np.asarray(x) + np.pi) % TAU - np.pi


@dataclass(frozen=True)
class CycleConfig:
    speed_profile: str = "density"  # density or constant (ambient arc-length speed)
    bins: int = 32
    smoothing: float = 1.0  # Gaussian smoothing in bins; 0 preserves original bin means
    bandwidth: float = 0.25  # radians, explicit and independent of sample count
    density_floor: float = 0.05  # fraction of mean angular density
    grid_size: int = 256
    period: float = 1.0
    orientation: int = 1
    attraction: float = 1.0  # off-curve contraction per period


class Cycle:
    """A geometric baseline; density is per radian, not per arc length."""

    def __init__(self, X, theta, config=CycleConfig(), sample_weights=None):
        c = self.config = config
        if (
            c.speed_profile not in {"density", "constant"}
            or c.bins < 4
            or c.grid_size < 16
            or c.period <= 0
            or c.bandwidth <= 0
            or c.smoothing < 0
            or not 0 < c.density_floor <= 1
            or c.orientation not in (-1, 1)
            or c.attraction < 0
        ):
            raise ValueError(
                "Invalid cycle parameters; see CycleConfig units and bounds."
            )
        theta = np.mod(np.asarray(theta), TAU)
        weights = (
            np.ones(len(X))
            if sample_weights is None
            else np.asarray(sample_weights, float)
        )
        if (
            weights.shape != (len(X),)
            or not np.isfinite(weights).all()
            or np.any(weights <= 0)
        ):
            raise ValueError(
                "sample_weights must be finite positive importance weights, one per cell."
            )
        weights = weights / weights.sum()
        self.sample_weights = weights
        bins = min(c.bins, max(4, len(X) // 4))
        centers = (np.arange(bins) + 0.5) * TAU / bins
        labels = np.minimum((theta * bins / TAU).astype(int), bins - 1)
        means = np.full((bins, X.shape[1]), np.nan)
        for i in range(bins):
            mask = labels == i
            if mask.any():
                means[i] = np.average(X[mask], axis=0, weights=weights[mask])
        valid = np.isfinite(means[:, 0])
        if valid.sum() < 4:
            raise ValueError(
                "Too few occupied angular bins; circular coordinates may have collapsed."
            )
        self.empty_bin_fraction = float(1 - valid.mean())
        for j in range(X.shape[1]):
            means[:, j] = np.interp(
                centers, centers[valid], means[valid, j], period=TAU
            )
        if c.smoothing:
            means = gaussian_filter1d(means, c.smoothing, axis=0, mode="wrap")
        self.spline = CubicSpline(
            np.r_[centers, centers[0] + TAU],
            np.vstack([means, means[:1]]),
            bc_type="periodic",
            extrapolate="periodic",
            axis=0,
        )
        self.grid = np.linspace(0, TAU, c.grid_size, endpoint=False)
        difference = wrap(self.grid[:, None] - theta[None, :])
        # Positive periodic kernel, normalized on the numerical grid.
        density = np.exp((np.cos(difference) - 1) / c.bandwidth**2) @ weights
        density = np.maximum(density, c.density_floor * density.mean())
        self.density = density / (TAU * density.mean())
        self.points = self.spline(self.grid)
        self.tangents = self.spline(self.grid, 1)
        # Geometry-first fitting need not infer timing from sampling density.
        # With clock_density=|gamma'|/length, ambient speed is length/period.
        length_element = np.linalg.norm(self.tangents, axis=1)
        self.length = float(TAU * length_element.mean())
        if self.length <= 1e-10:
            raise ValueError("Fitted loop has negligible length.")
        self.clock_density = (
            self.density.copy()
            if c.speed_profile == "density"
            else np.maximum(length_element, 1e-10) / self.length
        )
        self.clock_density /= TAU * self.clock_density.mean()
        self.velocities = self.velocity_at(self.grid)
        self.tree = cKDTree(self.points)
        self.noise_scale = float(
            np.median(np.linalg.norm(X - self.spline(theta), axis=1))
        )

    def density_at(self, theta):
        return np.interp(np.mod(theta, TAU), self.grid, self.density, period=TAU)

    def velocity_at(self, theta):
        angular_speed = self.config.orientation / (
            self.config.period * self.clock_density_at(theta)
        )
        return self.spline(theta, 1) * angular_speed[:, None]

    def clock_density_at(self, theta):
        return np.interp(np.mod(theta, TAU), self.grid, self.clock_density, period=TAU)

    def project(self, X):
        """Nearest grid point, refined locally along the periodic spline."""
        _, indices = self.tree.query(X)
        theta = self.grid[indices].copy()
        for _ in range(5):
            delta = self.spline(theta) - X
            tangent = self.spline(theta, 1)
            denominator = np.sum(tangent**2 + delta * self.spline(theta, 2), axis=1)
            step = np.sum(delta * tangent, axis=1) / np.maximum(denominator, 1e-8)
            theta = np.mod(theta - np.clip(step, -0.1, 0.1), TAU)
        distance = np.linalg.norm(X - self.spline(theta), axis=1)
        return theta, distance

    def predict(self, X):
        theta, _ = self.project(X)
        return self.velocity_at(theta) - self.config.attraction / self.config.period * (
            X - self.spline(theta)
        )

    def probability_coordinate(self, theta):
        """Cumulative angular mass in [0,1); one unit advances one full cycle."""
        # Trapezoidal cumulative integration includes the periodic endpoint.
        rho = np.r_[self.density, self.density[0]]
        cumulative = np.r_[
            0.0, np.cumsum((rho[:-1] + rho[1:]) / 2 * TAU / len(self.grid))
        ]
        return np.interp(np.mod(theta, TAU), np.r_[self.grid, TAU], cumulative)

    def time_coordinate(self, theta):
        """Fraction of reference traversal time, using the chosen speed profile."""
        rho = np.r_[self.clock_density, self.clock_density[0]]
        cumulative = np.r_[
            0.0, np.cumsum((rho[:-1] + rho[1:]) / 2 * TAU / len(self.grid))
        ]
        return np.interp(np.mod(theta, TAU), np.r_[self.grid, TAU], cumulative)
