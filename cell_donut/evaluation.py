"""Loop-following checks independent of speed accuracy and biological labels."""

import numpy as np
from scipy.spatial import cKDTree

from .cycle import TAU, wrap


def summarize_loop_following(trajectory, cycle, X, steps_per_period):
    angles, residuals = cycle.project(trajectory.reshape(-1, X.shape[1]))
    angles = angles.reshape(trajectory.shape[:2])
    residuals = residuals.reshape(trajectory.shape[:2])
    increments = wrap(np.diff(angles, axis=0))
    winding = increments.sum(axis=0) / TAU
    circulating = float(np.mean(np.abs(winding) >= 0.9))
    moving = np.abs(increments) > 1e-5
    direction = 1 if increments.sum() >= 0 else -1
    reverse = (
        float(np.mean(direction * increments[moving] < 0)) if moving.any() else 0.0
    )
    # Ignore initial contraction toward the loop when testing sustained drift.
    tail = trajectory[-steps_per_period:].reshape(-1, X.shape[1])
    cloud_tree = cKDTree(X)
    spacing = float(np.median(cloud_tree.query(X, k=min(6, len(X)))[0][:, -1]))
    spacing = max(spacing, 1e-8)
    support_distance = float(cloud_tree.query(tail)[0].mean())
    coverage_distance = float(cKDTree(tail).query(X)[0].mean())
    data_residual = cycle.project(X)[1]
    tube_radius = max(float(np.quantile(data_residual, 0.9)), 0.01)
    drift95 = float(np.quantile(residuals[-steps_per_period:], 0.95))
    support_ratio, coverage_ratio = (
        support_distance / spacing,
        coverage_distance / spacing,
    )
    flags = []
    if circulating < 0.9:
        flags.append("incomplete_circulation_or_stalling")
    if reverse > 0.02:
        flags.append("inconsistent_direction")
    if drift95 > tube_radius:
        flags.append("trajectories_leave_loop_tube")
    if support_ratio > 3:
        flags.append("trajectories_far_from_observed_cells")
    if coverage_ratio > 3:
        flags.append("poor_coverage_of_observed_cells")
    # Projection phase may jump during off-loop convergence. Keep that visible
    # separately; sustained circulation is checked on the final traversal window.
    initial_phase_jump = bool(
        np.max(np.abs(increments[:-steps_per_period])) > np.pi / 2
    )
    aliasing = bool(np.max(np.abs(increments[-steps_per_period:])) > np.pi / 2)
    if aliasing:
        flags.append("integration_resolution_requires_review")
    # No target speed, flux, exact period or biological phase term.
    score = -(
        2 * (1 - circulating)
        + reverse
        + drift95 / tube_radius
        + 0.1 * (support_ratio + coverage_ratio)
    )
    return {
        "loop_following_score": float(score),
        "loop_following_passed": not flags,
        "loop_following_flags": flags,
        "circulating_seed_fraction": circulating,
        "median_abs_winding": float(np.median(np.abs(winding))),
        "reverse_step_fraction": reverse,
        "tail_curve_distance_p95": drift95,
        "observed_loop_tube_radius": tube_radius,
        "trajectory_to_data_distance": support_distance,
        "data_to_trajectory_distance": coverage_distance,
        "trajectory_support_ratio": support_ratio,
        "data_coverage_ratio": coverage_ratio,
        "integration_aliasing_flag": aliasing,
        "initial_projection_phase_jump": initial_phase_jump,
    }
