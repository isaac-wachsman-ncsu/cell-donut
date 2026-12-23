# Validation report (2026-12-03)

## v0.2.1: loop-following is the primary goal

The new constant-speed preset was tested from 16 observed-cell starts over
three chosen cycle-time units. No biological phase labels entered fitting or
the primary score. With 256 integration steps per unit:

| Dataset | Starts circulating | Median net revolutions (absolute) | Late 95th-percentile distance to fitted loop |
|---|---:|---:|---:|
| Synthetic ellipse (160 cells) | 16/16 | 2.974 | 0.0124 |
| mESC (288 cells) | 16/16 | 2.982 | 0.0664 |
| scEU (1200-cell subset) | 16/16 | 2.981 | 0.0763 |

Distances are in each dataset's RMS-normalized fit space. The fitted-loop
distance decreases from the observed-cell initial noise. Repeating at 128
steps gave similar circulation and drift. Initial projection-phase jumps remain
recorded on real data; no large phase jumps were detected in the final traversal
window at either resolution. These are fixed-configuration geometric checks,
not proof that the constructed curve is the correct biological loop.

Raw results, source metadata, resolution comparisons and plots are under
`benchmarks/results/loop_following/`. Reproduce with
`python benchmarks/run_loop_following.py DATASET --path PATH`.
The geometry metric tests additionally reject stopped/escaping fields while
accepting a circulating field with a different speed.

`examples/02_loop_following.ipynb` executed six code cells. It compares four
smoothing/attraction settings at two seeds, aggregates results, refits the chosen
settings, plots observed-cell starts and checks numerical resolution. In that
example, smoothing=1 and attraction=2 had the best mean geometric score among
the four tested settings. This is not a universal optimum.

## Implementation checks

The scientific regression suite covers corrected/uncorrected spectral resistance
against a separate Laplacian-pseudoinverse computation; disconnected graph
rejection; valid integer cocycles and phase agreement; preprocessing reuse;
constant-flux and period scaling; reversal; transport marginal/time units;
prediction spaces and local support; topology-only fitting; portable result
export; AnnData identity/copy behavior; tuning failure records; differentiable
regularized OT; neural spline derivatives and period normalization; graph-OT
warm start and neural training; feature-order checks; public-loader schemas.

**24 tests passed** in the validation environment. Run `python -m pytest -q`.
Tests do not download data. PyTorch/AnnData tests are
skipped when their optional dependencies are absent. Installation was verified
with `pip install -e . --no-deps` in an environment with dependencies installed.

The example notebook's ten Python cells were executed with seven embedded
figures. Jupyter TCP and Unix-socket kernels were blocked in the validation
environment; `benchmarks/execute_notebook.py` executed the cells in one Python
namespace, embedded figures, and stopped on errors. Normal interactive Jupyter
launch itself was not verified here. Figures were visually inspected.

## Synthetic: three seeds, 300 cells, 12 features

Noise std=0.03; density modulation=0.6; period=1. Ground-truth phase and
velocity are not supplied to fitting. A global orientation reversal is allowed
when comparing vector direction. Default topology is used. Neural runs use 15
warm-start steps and 12 epochs with 48 RK4 steps. This is a short demonstration,
not a converged hyperparameter study.

| Metric | Baseline range | Neural range |
|---|---:|---:|
| Circular phase agreement (0-1) | 0.916-0.980 | 0.916-0.980 |
| Median velocity direction cosine | 0.9933-0.9961 | 0.9933-0.9961 |
| Relative speed L2 error | 0.136-0.199 | 0.131-0.197 |
| Median winding over T | approximately 1 | approximately 1 |
| Median endpoint closure, fit units | 0.000040-0.000072 | 0.000056-0.000084 |

Raw results: `benchmarks/results/synthetic.json`, `synthetic_neural.json`.
The neural speed error changed modestly; these runs do **not** establish a
general improvement over the geometric baseline. Both rely on the same fitted
loop, and some internal checks are satisfied by construction.

The notebook uses a separate 240-cell case with density modulation 0.4. Its
neural median direction cosine is about 0.995 and relative speed L2 error about
0.143. The speed-validation plot exposes localized errors despite good direction.

## Historical solver sanity run

One short legacy run used the same normalized coordinates and spectral angles
on 160 synthetic cells, with 20 initialization epochs and 10 training epochs.
It completed about 0.032 revolutions over T. Settings and diagnostics are in
`benchmarks/results/legacy_shared_input.json`. This detects a slow-flow outcome
under that particular configuration, **not** a fair exhaustive comparison with
the legacy method or proof that it cannot be tuned successfully. The legacy
source was preserved for further controlled comparisons.

## Bundled mechanistic oscillator

The repository's 3000-cell, 8-feature mechanistic simulation was also evaluated,
using its known period of approximately 24.979 hours, 5 PCs, knn=30 and
scale_fraction=0.85. The baseline recovered phase agreement about **0.925**,
median direction cosine **0.973**, and relative speed L2 error **0.249** against
the stored derivative field. Winding was approximately one over the configured
period. This is one configuration/seed, not a robustness study; neural refinement
on this fixture has not been validated. A neighboring knn=15 configuration
failed the graph transport marginal tolerance, recorded in `mechanistic.json`.

Reproduce with `python benchmarks/run_mechanistic.py`; full metrics/settings
are in `benchmarks/results/mechanistic_ground_truth.json`.

## mESC exploratory topology

Public source: Cyclum's unperturbed 288-cell TPM fixture, pinned revision and
checksums in `benchmarks/results/mesc_public.json`. Two 5-PC settings passed
topological checks, but phase-label silhouettes were only about 0.057-0.068.
The 20-PC setting failed because the selected Rips complex was disconnected.

A larger exploratory search, including 1507 matched annotated cell-cycle genes,
is recorded in `mesc_topology.json`. Some leading H1 classes were weakly separated
from competing classes. Those executions do **not** establish reliable cell-cycle
recovery. Biological speed was not validated on the stage-sorted sample.

## scEU exploratory topology

Public RPE1 file 47439641, default Pulse subset, followed by an explicitly
recorded random 1200-cell subset (seed 0); topology uses at most 400 landmarks.
With 1000 high-variance genes, normalized/log counts and 5 or 10 PCs, two settings
returned angles with FUCCI phase agreement about 0.495 and 0.393. The 20-PC
setting failed the selected-complex connectivity check. Source/checksums and
settings are in `sceu_public.json`.

Exploratory full baseline fits are recorded separately in `sceu_trials.json`:
they showed large curve residuals and integration/closure issues. They must not
be interpreted as successful biological velocity recovery. Sampling design was
marked unknown. No neural real-data improvement has been established.

## Remaining work and limits

- Establish robust real-data preprocessing and cycle-selection recipes, with
  independent validation and repeated seeds. Neither scEU nor mESC is solved
  by the current limited experiments.
- Expand mechanistic-oscillator validation across seeds, noise, stiff segments,
  and neural refinement; the current result is one baseline configuration.
- More reliable curve estimation and support selection may be needed where a
  single smoothed loop poorly represents noisy expression data.
- Dense landmark topology trades coverage for runtime; uniform subsampling may
  omit rare states. There is no calibrated statistical confidence interval.
- The neural model constrains direction/geometry and period. It cannot repair
  incorrect topology and should be compared with the baseline, not assumed better.
- Exact timing and biological raw-count derivatives are not identifiable from
  this snapshot-only model without extra assumptions/evidence.
- Full model checkpoint/reload, resumable sweeps, sparse streaming and GPU
  validation are not implemented or verified.

This is a clean, inspectable research foundation with explicit numerical and
mathematical contracts. Good biological results remain an empirical research
objective, not an accomplished claim.
