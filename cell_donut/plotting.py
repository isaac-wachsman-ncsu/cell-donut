"""Consistent fit-space plots. All functions return Matplotlib axes/figures."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from sklearn.decomposition import PCA


def _result(value):
    return value.result_ if hasattr(value, "result_") else value


def _projection(result):
    if result.coordinates.shape[1] == 2:
        return lambda x: x, lambda v: v
    pca = PCA(2).fit(result.coordinates)
    return pca.transform, lambda v: v @ pca.components_.T


def plot_persistence(value, ax=None):
    r = _result(value)
    topology = r.topology if hasattr(r, "topology") else r
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4))
    dgm = topology.diagrams[1]
    finite = dgm[np.isfinite(dgm[:, 1])]
    maximum = (
        max(
            float(finite.max()) if len(finite) else 0,
            float(dgm[:, 0].max()) if len(dgm) else 1,
            1e-8,
        )
        * 1.05
    )
    ax.plot([0, maximum], [0, maximum], color=".7", lw=1)
    ax.scatter(finite[:, 0], finite[:, 1], s=18, color="#5e748d", label="H1 classes")
    unresolved = dgm[~np.isfinite(dgm[:, 1])]
    if len(unresolved):
        ax.scatter(
            unresolved[:, 0],
            np.full(len(unresolved), maximum),
            marker="^",
            color="#cf5d37",
            label="Unresolved death (infinite)",
        )
    if hasattr(topology, "interval"):
        birth, death = topology.interval
        ax.scatter(
            [birth],
            [death],
            s=100,
            marker="*",
            color="#cf5d37",
            label="Selected class",
            zorder=3,
        )
    ax.set(
        xlabel="Birth (spectral distance)",
        ylabel="Death (spectral distance)",
        title="Persistent cohomology",
    )
    ax.legend(frameon=False)
    return ax


def plot_velocity(value, *, baseline=False, ax=None):
    r = _result(value)
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))
    points, vectors = _projection(r)
    x, curve = points(r.coordinates), points(r.cycle.points)
    ax.scatter(*x.T, c=r.theta, cmap="twilight", s=9, alpha=0.45, linewidths=0)
    ax.plot(*np.vstack([curve, curve[0]]).T, color=".2", lw=1.5)
    idx = np.arange(0, len(x), max(1, len(x) // 120))
    velocity = vectors(r.baseline_velocity if baseline else r.velocity)
    ax.quiver(
        x[idx, 0],
        x[idx, 1],
        velocity[idx, 0],
        velocity[idx, 1],
        np.linalg.norm(
            r.baseline_velocity[idx] if baseline else r.velocity[idx], axis=1
        ),
        cmap="viridis",
        angles="xy",
        width=0.004,
    )
    ax.set(
        title="Baseline velocity" if baseline else "Velocity field",
        xlabel="Plot component 1",
        ylabel="Plot component 2",
    )
    ax.set_aspect("equal", adjustable="datalim")
    return ax


def plot_trajectories(model, *, duration=None, steps=256, baseline=False, ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))
    r = model.result_
    project, _ = _projection(r)
    path, times = model.simulate(duration=duration, steps=steps, baseline=baseline)
    projected = project(path.reshape(-1, path.shape[-1])).reshape(
        path.shape[0], path.shape[1], 2
    )
    background = project(r.coordinates)
    ax.scatter(*background.T, color=".75", s=7, alpha=0.4, linewidths=0)
    for i in range(projected.shape[1]):
        segments = np.stack([projected[:-1, i], projected[1:, i]], axis=1)
        collection = LineCollection(segments, cmap="viridis", linewidth=0.9, alpha=0.75)
        collection.set_array(times[:-1])
        ax.add_collection(collection)
    ax.scatter(
        *projected[0].T, facecolors="none", edgecolors="#245b57", s=30, label="Start"
    )
    ax.scatter(*projected[-1].T, color="#cf5d37", marker="*", s=35, label="End")
    ax.set(
        title="One-period trajectories",
        xlabel="Plot component 1",
        ylabel="Plot component 2",
    )
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(frameon=False)
    return ax


def plot_circular_distribution(value, labels=None, ax=None):
    r = _result(value)
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 5), subplot_kw={"projection": "polar"})
    if labels is None:
        ax.scatter(
            r.theta, np.ones(len(r.theta)), c=r.theta, cmap="twilight", s=14, alpha=0.6
        )
    else:
        labels = np.asarray(labels)
        if labels.shape != r.theta.shape:
            raise ValueError("labels must match cell order and number.")
        for i, name in enumerate(np.unique(labels)):
            mask = labels == name
            ax.scatter(
                r.theta[mask],
                np.full(mask.sum(), 1 + 0.08 * i),
                s=12,
                alpha=0.65,
                label=str(name),
            )
        ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), frameon=False)
    ax.set_yticks([])
    ax.set_title("Circular coordinates")
    return ax


def plot_loop_following(model, *, periods=3, steps_per_period=128, n_seeds=16):
    """Observed-cell starts, multi-cycle paths, progress, and off-loop drift."""
    from .cycle import TAU, wrap

    r = model.result_
    indices = np.sort(
        np.random.default_rng(model.config.seed).choice(
            len(r.coordinates), min(n_seeds, len(r.coordinates)), replace=False
        )
    )
    path, times = model.simulate(
        seeds=r.coordinates[indices],
        seed_space="fit",
        duration=periods * model.config.cycle.period,
        steps=periods * steps_per_period,
    )
    project, _ = _projection(r)
    xy = project(path.reshape(-1, path.shape[-1])).reshape(*path.shape[:2], 2)
    angles, distance = r.cycle.project(path.reshape(-1, path.shape[-1]))
    angles = angles.reshape(path.shape[:2])
    progress = (
        np.r_[
            np.zeros((1, path.shape[1])),
            np.cumsum(wrap(np.diff(angles, axis=0)), axis=0),
        ]
        / TAU
    )
    distance = distance.reshape(path.shape[:2])
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    plot_velocity(r, ax=axes[0, 0])
    axes[0, 0].set_title("Field at observed cells")
    cloud = project(r.coordinates)
    axes[0, 1].scatter(*cloud.T, color=".8", s=8, alpha=0.5)
    for i in range(path.shape[1]):
        axes[0, 1].plot(*xy[:, i].T, lw=0.8, alpha=0.7)
    axes[0, 1].scatter(
        *xy[0].T,
        facecolors="none",
        edgecolors="black",
        s=30,
        label="Observed-cell starts",
    )
    axes[0, 1].set(
        title="Several cycles from observed cells",
        xlabel="Plot component 1",
        ylabel="Plot component 2",
    )
    axes[0, 1].set_aspect("equal", adjustable="datalim")
    axes[0, 1].legend(frameon=False, fontsize=8)
    clock = times / model.config.cycle.period
    axes[1, 0].plot(clock, progress, lw=0.8, alpha=0.7)
    axes[1, 0].set(
        title="Sustained circulation (either orientation)",
        xlabel="Chosen cycle-time units",
        ylabel="Net revolutions",
    )
    axes[1, 1].plot(
        clock,
        np.median(distance, axis=1),
        color="#245b57",
        label="Median distance to loop",
    )
    axes[1, 1].plot(
        clock,
        np.quantile(distance, 0.95, axis=1),
        color="#cf5d37",
        label="95th percentile",
    )
    axes[1, 1].set(
        title="Convergence and drift",
        xlabel="Chosen cycle-time units",
        ylabel="Distance in full fit space",
    )
    axes[1, 1].legend(frameon=False)
    fig.suptitle("Loop-following comes first", fontsize=17)
    return fig


def plot_diagnostics(model):
    r = model.result_
    with plt.rc_context({"axes.spines.top": False, "axes.spines.right": False}):
        fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
        plot_persistence(r, axes[0, 0])
        project, _ = _projection(r)
        x = project(r.coordinates)
        curve = project(r.cycle.points)
        axes[0, 1].scatter(*x.T, c=r.theta, cmap="twilight", s=9, alpha=0.6)
        axes[0, 1].plot(*np.vstack([curve, curve[0]]).T, color="#243c3c", lw=2)
        axes[0, 1].set(
            title="Recovered loop and phase",
            xlabel="Plot component 1",
            ylabel="Plot component 2",
        )
        axes[0, 1].set_aspect("equal", adjustable="datalim")
        grid = r.cycle.grid
        axes[0, 2].plot(grid, r.cycle.density, color="#245b57")
        axes[0, 2].set(
            title="Angular sampling density",
            xlabel="Angle (radians)",
            ylabel="Probability / radian",
        )
        plot_velocity(r, ax=axes[1, 0])
        plot_trajectories(model, ax=axes[1, 1])
        if r.history:
            for key, values in r.history.items():
                if key != "initialization" and values:
                    axes[1, 2].plot(values, label=key)
            axes[1, 2].set_yscale("symlog", linthresh=1e-5)
            axes[1, 2].set(
                title="Neural refinement losses",
                xlabel="Epoch",
                ylabel="Unweighted loss",
            )
            axes[1, 2].legend(frameon=False, fontsize=8)
        else:
            axes[1, 2].plot(
                grid, np.linalg.norm(r.cycle.velocities, axis=1), color="#cf5d37"
            )
            axes[1, 2].set(
                title="Density-derived baseline speed",
                xlabel="Angle (radians)",
                ylabel="Fit units / time",
            )
        fig.suptitle("CELL DONUT  /  Inspect every stage", fontsize=17, color="#243c3c")
    return fig
