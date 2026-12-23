"""Reproduce exploratory public-data topology checks; no biological-speed claim.

Examples:
python benchmarks/run_public.py mesc --download
python benchmarks/run_public.py sceu --download
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import silhouette_score

from cell_donut import CellDonut, PipelineConfig, PreprocessConfig, TopologyConfig
from cell_donut.datasets import load_mesc, load_sceu
from cell_donut.pipeline import json_safe
from cell_donut.tuning import circular_order_score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("mesc", "sceu"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--path", default=None)
    args = parser.parse_args()
    if args.dataset == "mesc":
        data = load_mesc(args.path or "data_cache/mesc", download=args.download)
        settings = [(5, 10), (5, 30), (20, 30)]
        X, labels = data.X, data.labels
        kind = "tpm"
    else:
        data = load_sceu(args.path or "data_cache/rpe1.h5ad", download=args.download)
        settings = [(5, 15), (10, 30), (20, 60)]
        subset = np.sort(
            np.random.default_rng(0).choice(
                len(data.cell_ids), min(1200, len(data.cell_ids)), replace=False
            )
        )
        X, labels = data.X[subset], data.labels[subset]
        kind = "counts"
    rows = []
    for components, knn in settings:
        config = PipelineConfig(
            preprocessing=PreprocessConfig(
                input_kind=kind, n_components=components, max_features=1000
            ),
            topology=TopologyConfig(knn=knn, scale_fraction=0.85),
        )
        record = {"pca": components, "knn": knn, "scale_fraction": 0.85}
        try:
            model = CellDonut(config).fit_coordinates(X)
            record.update(status="ok", diagnostics=model.topology_.diagnostics)
            if args.dataset == "mesc":
                embedding = np.column_stack(
                    [np.cos(model.theta_), np.sin(model.theta_)]
                )
                record["phase_label_silhouette"] = float(
                    silhouette_score(embedding, labels)
                )
            else:
                record["phase_agreement"] = circular_order_score(model.theta_, labels)
        except Exception as exc:
            record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        rows.append(record)
        print(json.dumps(json_safe(record)), flush=True)
    destination = Path(f"benchmarks/results/{args.dataset}_public.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(
            json_safe(
                {
                    "source": data.metadata,
                    "n_cells": X.shape[0],
                    "subset_seed": 0,
                    "trials": rows,
                }
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
