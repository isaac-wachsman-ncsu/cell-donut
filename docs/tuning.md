# Tune in stages

## Primary objective: follow the loop

Start from `PipelineConfig.loop_following()`: constant ambient speed along the
recovered curve, with attraction toward it. This chosen clock gives a simple
first field; it does not infer biological timing from sampling density. The
existing density-speed profile remains available for the second stage.

`tune` defaults to `objective="loop_following"` and this preset when no base
configuration is supplied. The score uses circulation, late off-loop drift,
trajectory support and coverage of observed cells. It excludes flux error,
physical-speed error, exact return time and phase-label agreement. Particles
start at observed cells and run for three chosen cycle-time units. Either
consistent orientation is acceptable; stalling and escape fail.

```python
from cell_donut import PipelineConfig
from cell_donut.tuning import tune, summarize_trials

trials = tune(X, {"cycle.smoothing": [.5, 1.0],
                  "cycle.attraction": [.5, 2.0]},
              base=PipelineConfig.loop_following(), seeds=(0, 1, 2))
settings = summarize_trials(trials)
```

Select settings using passing fraction across seeds, then mean score, rather
than choosing a lucky seed. Distances are compared to local data spacing using
heuristic thresholds; passing does not prove the biological loop is correct.
Initial projection phase jumps are recorded separately from sustained
phase-tracking warnings. Compare integration resolutions when warnings remain.

For the earlier flux/period-sensitive ranking, explicitly select
`objective="density_dynamics"`. An optional scorer overrides the numerical
score, while the objective determines quality gates.

The executed `examples/02_loop_following.ipynb` demonstrates a grid, aggregate
selection, refit, multi-cycle plots and a numerical-resolution check.

## Secondary density and biological validation

1. **Preprocessing/topology.** Inspect persistence, graph connectivity, class,
   integer lift and independent phase labels. Vary gene selection, PCA, knn,
   class rank, scale_fraction and landmark cap. Start with `fit_coordinates`.
2. **Curve/density.** Inspect residuals, empty bins, derivative stability,
   bandwidth and floor. Compare several seeds and nearby settings. Confirm
   sampling design and set period/orientation before interpreting speed.
3. **Transport.** Check forward mass, marginal residual, displacement and dt.
4. **Neural refinement.** Enable graph warm start, then tune learning rate,
   flux/stationarity weights, integration steps and Sinkhorn accuracy. Compare
   baseline and neural results at the same evaluation resolution.
5. **External evaluation.** Use synthetic true phase/direction/speed and
   independent real-data phase/time labels. Freeze settings before final testing.

```python
from cell_donut import PipelineConfig, synthetic_cycle
from cell_donut.tuning import tune

data = synthetic_cycle()
trials = tune(data.X,
    {"topology.knn": [10, 15], "cycle.bandwidth": [.2, .35]},
    base=PipelineConfig(), seeds=(0, 1, 2), sampling_design="natural",
    output="runs/topology_density")
```

Each run records settings, seed, diagnostics and failures. The explicitly chosen
density-dynamics ranking uses winding/closure/flux/residual checks, **not differently weighted training
losses**. Quality-failed runs cannot outrank passing runs. Ranking is per run;
inspect variability across seeds rather than selecting a lucky seed.

Optional `scorer(model)->float` can supply an external validation metric (higher
is better). Use validation data, not the final test set. Default consistency
checks can favor oversmoothed loops and cannot replace biological validation.
No labels are passed into fit by this utility.

Sweeps currently recompute the full pipeline for independence. Start small;
caching/parallel workers are future optimizations. `tune` records exceptions;
direct `fit` raises. Dense persistence remains capped by landmark count.
