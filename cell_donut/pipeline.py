"""One array-first pipeline with inspectable intermediate scientific results."""

import json
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from sklearn.neighbors import NearestNeighbors

from .config import (
    CycleConfig,
    PreprocessConfig,
    TopologyConfig,
    TrainingConfig,
    TransportConfig,
)
from .cycle import Cycle, wrap
from .data import Preprocessor, from_anndata, matrix
from .topology import TopologyResult, fit_topology
from .transport import TransportResult, initialize_transport


@dataclass(frozen=True)
class PipelineConfig:
    preprocessing: PreprocessConfig = field(default_factory=PreprocessConfig)
    topology: TopologyConfig = field(default_factory=TopologyConfig)
    cycle: CycleConfig = field(default_factory=CycleConfig)
    transport: TransportConfig = field(default_factory=TransportConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    seed: int = 0

    @classmethod
    def loop_following(cls):
        """Simple geometric traversal first; biological timing is deferred."""
        return cls(
            cycle=CycleConfig(speed_profile="constant"),
            training=TrainingConfig(stationarity_weight=0.0),
        )


@dataclass
class CycleResult:
    """All coordinates/vectors here are in the normalized fit space."""

    coordinates: np.ndarray
    theta: np.ndarray
    baseline_velocity: np.ndarray
    velocity: np.ndarray
    cell_ids: np.ndarray
    topology: TopologyResult
    cycle: Cycle
    transport: TransportResult
    history: dict
    diagnostics: dict
    config: dict

    def save(self, directory):
        """Portable arrays + configuration, without pickled code or input mutation.

        This is a scientific result export, not a resumable fitted-model checkpoint.
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            directory / "result.npz",
            coordinates=self.coordinates,
            theta=self.theta,
            velocity=self.velocity,
            baseline_velocity=self.baseline_velocity,
            cell_ids=self.cell_ids,
            loop=self.cycle.points,
            loop_velocity=self.cycle.velocities,
            density=self.cycle.density,
            clock_density=self.cycle.clock_density,
            theta_grid=self.cycle.grid,
            landmark_indices=self.topology.landmark_indices,
            resistance=self.topology.distance,
            persistence_h0=self.topology.diagrams[0],
            persistence_h1=self.topology.diagrams[1],
            transport_plan=self.transport.plan,
        )
        (directory / "run.json").write_text(
            json.dumps(
                json_safe(
                    {
                        "config": self.config,
                        "diagnostics": self.diagnostics,
                        "history": self.history,
                    }
                ),
                indent=2,
                allow_nan=False,
            )
        )
        return directory


def json_safe(value):
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


class CellDonut:
    def __init__(self, config=PipelineConfig()):
        self.config = config

    def fit_coordinates(self, X):
        """Topology and angles only; valid even when sampling cannot identify speed.

        Populates coordinates_, theta_, topology_, preprocessor_. No velocity
        or density is inferred. fit(X) continues through the remaining stages.
        """
        self.preprocessor_ = Preprocessor(self.config.preprocessing, self.config.seed)
        Z = self.preprocessor_.fit_transform(X)
        topology = fit_topology(Z, self.config.topology, self.config.seed)
        self.landmark_X_ = Z[topology.landmark_indices]
        self.landmark_theta_ = topology.theta
        self.neighbors_ = NearestNeighbors(
            n_neighbors=min(6, len(self.landmark_X_))
        ).fit(self.landmark_X_)
        self.support_radius_ = float(
            np.quantile(self.neighbors_.kneighbors(self.landmark_X_)[0][:, -1], 0.95)
        )
        theta, confidence = self._extend_theta(Z)
        theta[topology.landmark_indices] = topology.theta
        self.coordinates_, self.theta_, self.topology_ = Z, theta, topology
        self.extension_concentration_ = confidence
        if np.mean(confidence >= 0.5) < 0.95:
            warnings.warn(
                "More than 5% of cells have ambiguous landmark phase interpolation; increase landmarks or inspect topology/preprocessing.",
                UserWarning,
            )
        # A new coordinate fit invalidates any earlier fitted velocity field.
        self.model_ = None
        for attribute in ("result_", "cycle_"):
            if hasattr(self, attribute):
                delattr(self, attribute)
        return self

    def fit(
        self,
        X,
        *,
        cell_ids=None,
        sample_weights=None,
        sampling_design="unknown",
        temporal_anchor=None,
    ):
        """Fit from arrays/DataFrames; raw counts require an explicit input_kind.

        sampling_design: unknown, natural, or stratified. Stratified sampling
        requires importance weights before density-based velocity estimation.
        temporal_anchor: optional (source, target, duration) in INPUT feature space.
        """
        if sampling_design not in {"unknown", "natural", "stratified"}:
            raise ValueError("sampling_design must be unknown, natural, or stratified.")
        if (
            sampling_design == "stratified"
            and sample_weights is None
            and self.config.cycle.speed_profile == "density"
        ):
            raise ValueError(
                "Stratified sampling supports topology/ordering, but density-based speed requires importance weights. Use fit_topology for ordering alone."
            )
        if (
            sampling_design == "unknown"
            and self.config.cycle.speed_profile == "density"
        ):
            warnings.warn(
                "Sampling design is unknown: speed reflects empirical density under the closed-loop constant-flux assumption.",
                UserWarning,
            )
        if cell_ids is None and hasattr(X, "index"):
            cell_ids = np.asarray(X.index).astype(str)
        feature_names = (
            np.asarray(X.columns).astype(str) if hasattr(X, "columns") else None
        )
        X = matrix(X)
        ids = (
            np.arange(len(X)).astype(str)
            if cell_ids is None
            else np.asarray(cell_ids).astype(str)
        )
        if ids.shape != (len(X),) or len(set(ids)) != len(X):
            raise ValueError("cell_ids must contain one unique identifier per cell.")
        # Validate weights before any expensive persistence computation.
        if sample_weights is not None:
            sw = np.asarray(sample_weights, float)
            if sw.shape != (len(X),) or not np.isfinite(sw).all() or np.any(sw <= 0):
                raise ValueError(
                    "sample_weights must be finite positive values, one per cell."
                )
        self.fit_coordinates(X)
        self.preprocessor_.feature_names_in_ = feature_names
        Z, theta, topology = self.coordinates_, self.theta_, self.topology_
        confidence = self.extension_concentration_
        cycle = Cycle(Z, theta, self.config.cycle, sample_weights)
        transport = initialize_transport(
            self.landmark_X_,
            topology.theta,
            topology.distance,
            cycle,
            self.config.transport,
        )
        self.cycle_ = cycle
        baseline = cycle.predict(Z)
        self.model_ = None
        history = {}
        if self.config.training.epochs:
            from .neural import train_field

            anchor = None
            if temporal_anchor is not None:
                source, target, duration = temporal_anchor
                anchor = (
                    self.preprocessor_.transform(source),
                    self.preprocessor_.transform(target),
                    duration,
                )
            self.model_, history = train_field(
                Z,
                theta,
                cycle,
                transport,
                topology.landmark_indices,
                self.config.training,
                self.config.seed,
                anchor,
            )
        elif temporal_anchor is not None:
            raise ValueError("Temporal anchors require training.epochs > 0.")
        velocity = self._predict_fit(Z)
        diagnostics = {
            **topology.diagnostics,
            **transport.diagnostics,
            "sampling_design": sampling_design,
            "importance_weighted": sample_weights is not None,
            "empty_bin_fraction": cycle.empty_bin_fraction,
            "median_curve_residual": cycle.noise_scale,
            "minimum_extension_concentration": float(confidence.min()),
            "phase_supported_fraction": float(np.mean(confidence >= 0.5)),
            "neural_refinement": self.model_ is not None,
            "transport_time_step": transport.time_step,
            "coordinate_space": "normalized_fit",
            "time_unit": "user_period_units",
            "speed_profile": self.config.cycle.speed_profile,
            "speed_interpretation": "chosen_geometric_clock"
            if self.config.cycle.speed_profile == "constant"
            else "empirical_density_clock",
        }
        self.result_ = CycleResult(
            Z,
            theta,
            baseline,
            velocity,
            ids,
            topology,
            cycle,
            transport,
            history,
            diagnostics,
            asdict(self.config),
        )
        self.result_.diagnostics.update(self.evaluate())
        d = self.result_.diagnostics
        flags = []
        if d["dominance_ratio"] < 2:
            flags.append("weak_h1_dominance")
        if d["phase_supported_fraction"] < 0.95:
            flags.append("ambiguous_phase_extension")
        if d["median_curve_residual"] > 0.3:
            flags.append("large_curve_residual")
        if abs(d["median_winding"] - self.config.cycle.orientation) > 0.2:
            flags.append("incorrect_winding_or_integration_error")
        if d["median_cycle_closure"] > 0.15:
            flags.append("poor_period_closure_or_integration_error")
        if d["empty_bin_fraction"] > 0.3:
            flags.append("poor_angular_coverage")
        d["quality_flags"], d["quality_passed"] = flags, not flags
        if flags:
            warnings.warn("Fit requires review: " + ", ".join(flags), UserWarning)
        return self

    def fit_anndata(self, adata, *, layer=None, obsm=None, **kwargs):
        X, ids = from_anndata(adata, layer=layer, obsm=obsm)
        self.fit(X, cell_ids=ids, **kwargs)
        if obsm is None:
            self.preprocessor_.feature_names_in_ = np.asarray(adata.var_names).astype(
                str
            )
        return self

    def _extend_theta(self, Z):
        distance, index = self.neighbors_.kneighbors(Z)
        weight = 1 / np.maximum(distance, 1e-10) ** 2
        weight /= weight.sum(axis=1, keepdims=True)
        z = np.sum(weight * np.exp(1j * self.landmark_theta_[index]), axis=1)
        theta = np.mod(np.angle(z), 2 * np.pi)
        exact = distance[:, 0] < 1e-8
        theta[exact] = self.landmark_theta_[index[exact, 0]]
        return theta, np.abs(z)

    def circular_coordinate(
        self, X, *, return_diagnostics=False, allow_extrapolation=False
    ):
        """Local interpolation to nearby new cells; no global R^D guarantee."""
        if not hasattr(self, "topology_"):
            raise RuntimeError(
                "Call fit_coordinates or fit before circular_coordinate."
            )
        Z = self.preprocessor_.transform(X)
        angle, concentration = self._extend_theta(Z)
        distance = self.neighbors_.kneighbors(Z, n_neighbors=1)[0][:, 0]
        supported = (distance <= 2 * self.support_radius_) & (concentration >= 0.5)
        if not supported.all() and not allow_extrapolation:
            raise ValueError(
                "Some query cells are outside local support or have ambiguous phase; request diagnostics or explicitly allow_extrapolation."
            )
        return (
            (
                angle,
                {
                    "supported": supported,
                    "concentration": concentration,
                    "nearest_distance": distance,
                },
            )
            if return_diagnostics
            else angle
        )

    def _check_fitted(self):
        if not hasattr(self, "result_"):
            raise RuntimeError("Call fit before prediction/evaluation.")

    def _predict_fit(self, Z, baseline=False):
        if baseline or self.model_ is None:
            return self.cycle_.predict(Z)
        import torch

        device = next(self.model_.parameters()).device
        with torch.no_grad():
            chunks = [
                self.model_(torch.as_tensor(z, dtype=torch.float32, device=device))
                .cpu()
                .numpy()
                for z in np.array_split(Z, max(1, int(np.ceil(len(Z) / 512))))
            ]
        return np.concatenate(chunks)

    def predict(self, X, *, space="fit", baseline=False):
        """Input is always original feature space. Output space is explicit."""
        self._check_fitted()
        V = self._predict_fit(self.preprocessor_.transform(X), baseline)
        if space == "fit":
            return V
        if space == "transformed_expression":
            return self.preprocessor_.inverse_vectors(V)
        raise ValueError(
            "space must be fit or transformed_expression (selected log/coordinate features)."
        )

    def simulate(
        self,
        *,
        seeds=None,
        duration=None,
        steps=256,
        baseline=False,
        seed_space="input",
    ):
        """RK4 trajectories [steps+1, seeds, fit_dim].

        Seeds use original input features unless seed_space="fit" is explicit.

        By default start on the fitted loop, evenly spaced by angle. Temporal
        sampling is uniform; result times use the configured period units.
        """
        self._check_fitted()
        if seed_space not in {"input", "fit"}:
            raise ValueError("seed_space must be input or fit.")
        if steps < 1:
            raise ValueError("steps must be positive.")
        duration = self.config.cycle.period if duration is None else float(duration)
        if not np.isfinite(duration) or duration <= 0:
            raise ValueError("duration must be positive and finite.")
        x = (
            self.cycle_.points[:: max(1, len(self.cycle_.points) // 12)].copy()
            if seeds is None
            else self.preprocessor_.transform(seeds)
            if seed_space == "input"
            else matrix(seeds, "seeds")
        )
        if x.shape[1] != self.result_.coordinates.shape[1]:
            raise ValueError(
                "Seed dimension does not match the fitted coordinate space."
            )
        dt = duration / steps
        trajectory = [x]
        for _ in range(steps):
            k1 = self._predict_fit(x, baseline)
            k2 = self._predict_fit(x + dt / 2 * k1, baseline)
            k3 = self._predict_fit(x + dt / 2 * k2, baseline)
            k4 = self._predict_fit(x + dt * k3, baseline)
            x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            if not np.isfinite(x).all():
                raise FloatingPointError(
                    "Trajectory diverged; inspect the field and reduce the integration step."
                )
            trajectory.append(x)
        return np.stack(trajectory), np.linspace(0, duration, steps + 1)

    def evaluate_loop_following(
        self, *, periods=3, steps_per_period=128, n_seeds=16, baseline=False
    ):
        """Test circulation and proximity to both the fitted loop and observed cells.

        Starts from reproducibly selected observed cells, not points placed on
        the fitted spline. No phase labels, speed error, flux loss or exact
        return time enter the primary score. Numerical thresholds are heuristic.
        """
        from .evaluation import summarize_loop_following

        self._check_fitted()
        if periods < 2 or steps_per_period < 16 or n_seeds < 1:
            raise ValueError("Require periods>=2, steps_per_period>=16, n_seeds>=1.")
        X = self.result_.coordinates
        indices = np.sort(
            np.random.default_rng(self.config.seed).choice(
                len(X), min(n_seeds, len(X)), replace=False
            )
        )
        trajectory, _ = self.simulate(
            seeds=X[indices],
            seed_space="fit",
            duration=periods * self.config.cycle.period,
            steps=periods * steps_per_period,
            baseline=baseline,
        )
        metrics = summarize_loop_following(trajectory, self.cycle_, X, steps_per_period)
        metrics.update(
            evaluation_periods=periods,
            steps_per_period=steps_per_period,
            n_seeds=len(indices),
            seed_indices=indices.tolist(),
        )
        return metrics

    def evaluate(self, steps=128, *, baseline=False):
        """Common diagnostics independent of training weights; no scalar biological accuracy claim."""
        trajectory, times = self.simulate(steps=steps, baseline=baseline)
        angles, residuals = self.cycle_.project(
            trajectory.reshape(-1, trajectory.shape[-1])
        )
        angles = angles.reshape(trajectory.shape[:2])
        winding = np.sum(wrap(np.diff(angles, axis=0)), axis=0) / (2 * np.pi)
        grid = self.cycle_.points
        tangent = self.cycle_.tangents
        velocity = self._predict_fit(grid, baseline)
        angular_speed = np.sum(velocity * tangent, axis=1) / np.maximum(
            np.sum(tangent * tangent, axis=1), 1e-12
        )
        flux = self.cycle_.density * angular_speed
        return {
            "median_winding": float(np.median(winding)),
            "median_cycle_closure": float(
                np.median(np.linalg.norm(trajectory[-1] - trajectory[0], axis=1))
            ),
            "mean_trajectory_curve_distance": float(np.mean(residuals)),
            "relative_flux_rmse": float(
                np.sqrt(
                    np.mean(
                        (
                            flux * self.config.cycle.period
                            - self.config.cycle.orientation
                        )
                        ** 2
                    )
                )
            ),
            "minimum_on_cycle_speed": float(np.linalg.norm(velocity, axis=1).min()),
        }

    def write_anndata(self, adata, prefix="cell_donut", *, inplace=False):
        """Explicit output adapter; checks cell identity and order before writing."""
        self._check_fitted()
        if not np.array_equal(
            np.asarray(adata.obs_names).astype(str), self.result_.cell_ids
        ):
            raise ValueError(
                "AnnData cell identifiers/order do not match the fitted result."
            )
        target = adata if inplace else adata.copy()
        r = self.result_
        target.obs[f"{prefix}_theta"] = r.theta
        target.obsm[f"X_{prefix}"] = r.coordinates
        target.obsm[f"{prefix}_velocity"] = r.velocity
        target.uns[prefix] = {
            "config_json": json.dumps(json_safe(r.config), allow_nan=False),
            "diagnostics_json": json.dumps(json_safe(r.diagnostics), allow_nan=False),
        }
        return target
