"""Reproduce synthetic ground-truth checks from the repository root.

Usage: python benchmarks/run_synthetic.py [--neural]
"""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from cell_donut import CellDonut, PipelineConfig, TrainingConfig, synthetic_cycle
from cell_donut.pipeline import json_safe
from cell_donut.tuning import circular_order_score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--neural", action="store_true")
    args = parser.parse_args()
    rows = []
    config = PipelineConfig()
    if args.neural:
        config = replace(
            config,
            training=TrainingConfig(
                epochs=12,
                init_epochs=15,
                steps=48,
                batch_size=24,
                sinkhorn_iterations=40,
            ),
        )
    for seed in range(3):
        data = synthetic_cycle(n_cells=300, seed=seed)
        start = time.perf_counter()
        try:
            model = CellDonut(replace(config, seed=seed)).fit(
                data.X, sampling_design="natural"
            )
            velocity = model.predict(data.X, space="transformed_expression")
            truth = data.velocity[:, model.preprocessor_.features_]
            cosine = np.sum(velocity * truth, axis=1) / np.maximum(
                np.linalg.norm(velocity, axis=1) * np.linalg.norm(truth, axis=1), 1e-12
            )
            sign = 1 if np.median(cosine) >= 0 else -1
            row = {
                "seed": seed,
                "status": "ok",
                "phase_agreement": circular_order_score(
                    model.result_.theta, data.theta
                ),
                "median_velocity_cosine": float(np.median(sign * cosine)),
                "relative_speed_l2_error": float(
                    np.linalg.norm(
                        np.linalg.norm(velocity, axis=1) - np.linalg.norm(truth, axis=1)
                    )
                    / np.linalg.norm(truth)
                ),
                "diagnostics": model.result_.diagnostics,
            }
        except Exception as exc:
            row = {
                "seed": seed,
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            }
        row["elapsed_seconds"] = time.perf_counter() - start
        rows.append(row)
        print(json.dumps(json_safe(row)), flush=True)
    destination = Path(
        "benchmarks/results/synthetic_neural.json"
        if args.neural
        else "benchmarks/results/synthetic.json"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(json_safe(rows), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
