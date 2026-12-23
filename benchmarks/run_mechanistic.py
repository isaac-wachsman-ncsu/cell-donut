"""Evaluate the bundled mechanistic oscillator in its physical time units."""

import json
from pathlib import Path

import anndata as ad
import numpy as np

from cell_donut import (
    CellDonut,
    CycleConfig,
    PipelineConfig,
    PreprocessConfig,
    TopologyConfig,
)
from cell_donut.pipeline import json_safe
from cell_donut.tuning import circular_order_score


def main():
    source = Path("datasets/synthetic/cellcycle_limitcycle_scrna.h5ad")
    data = ad.read_h5ad(source)
    period = float(data.uns["model"]["period_hours"])
    config = PipelineConfig(
        preprocessing=PreprocessConfig(n_components=5),
        topology=TopologyConfig(knn=30, scale_fraction=0.85),
        cycle=CycleConfig(period=period),
    )
    model = CellDonut(config).fit(data.X, sampling_design="natural")
    velocity = model.predict(data.X, space="transformed_expression")
    truth = data.obsm["Field"][:, model.preprocessor_.features_]
    cosine = (velocity * truth).sum(1) / np.maximum(
        np.linalg.norm(velocity, axis=1) * np.linalg.norm(truth, axis=1), 1e-12
    )
    sign = 1 if np.median(cosine) >= 0 else -1
    result = {
        "source": str(source),
        "shape": list(data.shape),
        "period_hours": period,
        "phase_agreement": circular_order_score(
            model.theta_, data.obs["phase"].to_numpy() * 2 * np.pi
        ),
        "median_velocity_cosine": float(np.median(sign * cosine)),
        "relative_speed_l2_error": float(
            np.linalg.norm(
                np.linalg.norm(velocity, axis=1) - np.linalg.norm(truth, axis=1)
            )
            / np.linalg.norm(truth)
        ),
        "diagnostics": model.result_.diagnostics,
        "config": model.result_.config,
    }
    Path("benchmarks/results/mechanistic_ground_truth.json").write_text(
        json.dumps(json_safe(result), indent=2, allow_nan=False)
    )
    print(json.dumps(json_safe(result), indent=2))


if __name__ == "__main__":
    main()
