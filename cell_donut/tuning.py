"""Reproducible stage-specific experiments ranked by common diagnostics."""

import json
import traceback
from dataclasses import replace
from itertools import product
from pathlib import Path

import numpy as np

from .pipeline import CellDonut, PipelineConfig, json_safe


def circular_order_score(theta, reference):
    """Magnitude of phase agreement, invariant to global rotation/reversal.

    This measures agreement of angular parametrizations, not only cyclic order;
    nonuniform reparametrizations can lower the score despite correct ordering.
    """
    a, b = np.asarray(theta), np.asarray(reference)
    if (
        a.shape != b.shape
        or a.ndim != 1
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError(
            "Angles must be matching finite one-dimensional arrays in radians."
        )
    return float(
        max(abs(np.mean(np.exp(1j * (a - b)))), abs(np.mean(np.exp(1j * (a + b)))))
    )


def tune(
    X,
    grid,
    *,
    base=None,
    seeds=(0, 1, 2),
    output=None,
    sample_weights=None,
    sampling_design="unknown",
    scorer=None,
    objective="loop_following",
):
    """Grid keys use stage.parameter, e.g. topology.knn or cycle.bandwidth.

    Start with topology/preprocessing, then geometry/density, then training.
    Failures are retained. Default score is an internal consistency diagnostic,
    not held-out biological accuracy. A scorer(model)->float may supply an
    external validation metric; higher scores rank first.
    """
    keys = list(grid)
    if objective not in {"loop_following", "density_dynamics"}:
        raise ValueError("objective must be loop_following or density_dynamics.")
    if base is None:
        base = (
            PipelineConfig.loop_following()
            if objective == "loop_following"
            else PipelineConfig()
        )
    allowed = {"preprocessing", "topology", "cycle", "transport", "training"}
    records = []
    directory = Path(output) if output is not None else None
    if directory is not None:
        directory.mkdir(parents=True, exist_ok=True)
    for number, values in enumerate(product(*(grid[k] for k in keys))):
        parameters = dict(zip(keys, values))
        config = base
        for key, value in parameters.items():
            parts = key.split(".")
            if len(parts) != 2 or parts[0] not in allowed:
                raise ValueError(f"Invalid tuning key {key!r}; use stage.parameter.")
            stage, field = parts
            config = replace(
                config, **{stage: replace(getattr(config, stage), **{field: value})}
            )
        for seed in seeds:
            record = {"trial": number, "seed": seed, "parameters": parameters}
            try:
                model = CellDonut(replace(config, seed=seed)).fit(
                    X, sample_weights=sample_weights, sampling_design=sampling_design
                )
                d = model.result_.diagnostics
                loop = (
                    model.evaluate_loop_following()
                    if objective == "loop_following"
                    else None
                )
                quality_ok = (
                    loop["loop_following_passed"]
                    if loop is not None
                    else d["quality_passed"]
                )
                score = (
                    float(scorer(model))
                    if scorer is not None
                    else loop["loop_following_score"]
                    if loop is not None
                    else float(
                        -(
                            abs(d["median_winding"] - config.cycle.orientation)
                            + d["median_cycle_closure"]
                            + d["relative_flux_rmse"]
                            + d["median_curve_residual"]
                        )
                    )
                )
                if not np.isfinite(score):
                    raise ValueError("Scorer returned a non-finite value.")
                record.update(
                    status="ok" if quality_ok else "quality_failed",
                    score=score,
                    diagnostics=d,
                    objective=objective,
                    loop_following=loop,
                )
                if directory is not None:
                    model.result_.save(directory / f"trial_{number:03d}_seed_{seed}")
            except Exception as exc:
                record.update(
                    status="failed", score=None, error=f"{type(exc).__name__}: {exc}"
                )
                if directory is not None:
                    (directory / f"trial_{number:03d}_seed_{seed}.log").write_text(
                        traceback.format_exc()
                    )
            records.append(record)
            if directory is not None:
                (directory / "trials.json").write_text(
                    json.dumps(json_safe(records), indent=2, allow_nan=False)
                )
    # Failed-quality runs stay visible but cannot outrank a passing run.
    return sorted(
        records,
        key=lambda r: (
            r["status"] == "ok",
            r["score"] if r["score"] is not None else -np.inf,
        ),
        reverse=True,
    )


def summarize_trials(records):
    """Compare settings across seeds: passing fraction first, then mean score.

    Failed runs count against the passing fraction; a lucky seed cannot hide
    failures under the same settings. Scores remain objective-specific.
    """
    groups = {}
    for record in records:
        key = json.dumps(json_safe(record["parameters"]), sort_keys=True)
        groups.setdefault(key, []).append(record)
    summary = []
    for rows in groups.values():
        scores = [r["score"] for r in rows if r.get("score") is not None]
        summary.append(
            {
                "parameters": rows[0]["parameters"],
                "runs": len(rows),
                "pass_rate": sum(r["status"] == "ok" for r in rows) / len(rows),
                "mean_score": float(np.mean(scores)) if scores else None,
                "score_std": float(np.std(scores)) if scores else None,
                "seeds": [r["seed"] for r in rows],
            }
        )
    return sorted(
        summary,
        key=lambda r: (
            r["pass_rate"],
            r["mean_score"] if r["mean_score"] is not None else -np.inf,
        ),
        reverse=True,
    )
