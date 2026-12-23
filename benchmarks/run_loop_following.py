"""Evaluate circulation before timing/phase accuracy; all runs use constant speed.

python benchmarks/run_loop_following.py synthetic
python benchmarks/run_loop_following.py mesc --path data_cache/mesc
python benchmarks/run_loop_following.py sceu --path data_cache/rpe1.h5ad
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from cell_donut import (
    CellDonut,
    CycleConfig,
    PipelineConfig,
    PreprocessConfig,
    TopologyConfig,
    synthetic_cycle,
)
from cell_donut.datasets import load_mesc, load_sceu
from cell_donut.pipeline import json_safe
from cell_donut.plotting import plot_loop_following


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("synthetic", "mesc", "sceu"))
    parser.add_argument("--path")
    args = parser.parse_args()
    if args.dataset == "synthetic":
        X = synthetic_cycle(n_cells=160).X
        kind, design, source = "coordinates", "natural", {"synthetic_seed": 0}
    elif args.dataset == "mesc":
        data = load_mesc(args.path or "data_cache/mesc")
        X, kind, design, source = data.X, "tpm", "stratified", data.metadata
    else:
        data = load_sceu(args.path or "data_cache/rpe1.h5ad")
        indices = np.sort(
            np.random.default_rng(0).choice(
                len(data.cell_ids), min(1200, len(data.cell_ids)), replace=False
            )
        )
        X, kind, design, source = data.X[indices], "counts", "unknown", data.metadata
        source["subset_seed"] = 0
    config = PipelineConfig(
        preprocessing=PreprocessConfig(
            input_kind=kind, n_components=5, max_features=1000
        ),
        topology=TopologyConfig(
            knn=10 if args.dataset == "mesc" else 15, scale_fraction=0.85
        ),
        cycle=CycleConfig(speed_profile="constant"),
    )
    model = CellDonut(config).fit(X, sampling_design=design)
    resolution = {
        str(steps): model.evaluate_loop_following(steps_per_period=steps)
        for steps in (128, 256)
    }
    directory = Path("benchmarks/results/loop_following")
    directory.mkdir(parents=True, exist_ok=True)
    model.result_.save(directory / args.dataset)
    figure = plot_loop_following(model, steps_per_period=256)
    figure.savefig(directory / f"{args.dataset}.png", dpi=110)
    plt.close(figure)
    report = {
        "dataset": args.dataset,
        "shape": list(X.shape),
        "source": source,
        "config": model.result_.config,
        "loop_following": resolution["256"],
        "resolution_comparison": resolution,
    }
    (directory / f"{args.dataset}.json").write_text(
        json.dumps(json_safe(report), indent=2, allow_nan=False)
    )
    print(json.dumps(json_safe(report["resolution_comparison"]), indent=2))


if __name__ == "__main__":
    main()
