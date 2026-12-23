# Input/output contract

## Loop-first entry point (v0.2.1)

`PipelineConfig.loop_following()` selects `CycleConfig(speed_profile="constant")`
and disables density-stationarity refinement by default. The historical
`CycleConfig()` still uses `speed_profile="density"`. The `period` in constant
mode is a chosen traversal-time unit, not a measured biological cycle length.

`evaluate_loop_following(periods=3, steps_per_period=128, n_seeds=16)` starts from
observed cells and reports circulation, reversals, late drift, data support and
data coverage. Its score excludes flux, physical-speed error, exact return time
and phase labels. Heuristic quality flags require review, including any sustained
phase-tracking jumps. The evaluated seed indices are recorded.

`plot_loop_following(model)` shows the field, several cycles from observed-cell
starts, accumulated revolutions and distance to the loop. All distance metrics
use the full fit space; only the displayed paths are projected to 2-D.

`simulate(..., seed_space="fit")` explicitly accepts fit-space seed coordinates;
the default remains original input-space features. Constant-clock fitting is
allowed with stratified sampling because it makes no residence-time claim.

## Inputs and preprocessing

`CellDonut(config).fit(X, ...)` accepts a finite cells-by-features NumPy array,
SciPy sparse matrix or numerical DataFrame. Require at least eight cells and
two varying features. Inputs are copied. Sparse inputs are densified only below
50 million entries; larger inputs require feature/cell subsetting first.

`fit_anndata(adata, layer=None, obsm=None)` explicitly selects X, one layer or
one embedding. Selecting both a layer and embedding raises. Cell IDs are
preserved. `fit` accepts `cell_ids`; DataFrame indices are used automatically.

| PreprocessConfig.input_kind | Processing |
|---|---|
| coordinates (default) | no expression normalization |
| counts | normalize each cell to library_size, then log1p |
| tpm | log1p without another library normalization |
| log | already transformed; no second log |

Remove constant features, optionally select highest-variance features (default
at most 2000), optionally standardize genes, optionally PCA (at most 20
components), then apply one common RMS normalization. Variance selection is
not a batch-aware HVG procedure. Subset cell-cycle genes explicitly if desired.

`preprocessor_` stores selection/scales/PCA. New input must have **identical
feature identity and order**. DataFrame names/order are checked when known;
arrays can check count, not identity. Preserve names/order outside the estimator.

## Topology only

`compute_persistence(X_fit, config, seed)` returns spectral distances,
adjacency, landmark indices, diagrams and cocycles before choosing any class or
smoothing scale. `plot_persistence` accepts this result. Use it to inspect a
failure where circular-coordinate fitting cannot find a supported scale.

`fit_coordinates(X)` returns self with `coordinates_`, `theta_`, `topology_`,
`preprocessor_`. No density/speed assumption is made. Fitting coordinates again
invalidates any earlier velocity fit. Use this for stratified samples and
early-stage tuning.

## Full result

`model.result_` is a `CycleResult`:

| Field | Shape / meaning |
|---|---|
| coordinates | N by d, normalized fit space |
| theta | N, radians in [0,2*pi) |
| baseline_velocity | N by d, geometric inverse-density model |
| velocity | N by d, neural field if trained, otherwise baseline |
| cell_ids | N identifiers in input order |
| topology | resistance, adjacency, diagrams, class, scale, cocycles |
| cycle | periodic spline, grid, curve, tangents, density, targets |
| transport | landmark plan, displacement, duration, velocity, diagnostics |
| history | separate unweighted loss curves and initialization loss |
| diagnostics | graph, transport, geometry, dynamical checks |
| config | nested settings including seed |

Time units come from `CycleConfig.period`. Default T=1 means relative cycle
units. Hours/minutes are not inferred automatically.

`quality_passed` and `quality_flags` in diagnostics summarize heuristic checks
for weak persistence, ambiguous interpolation, curve residual, winding, closure
and angular coverage. A completed fit can still be flagged and emit a warning;
completion does not imply a biologically valid result.

`predict(X_new, space="fit")` always accepts ORIGINAL-space input, applies
stored preprocessing and returns fit-space vectors. With
`space="transformed_expression"`, returns vectors in selected transformed
features after the PCA/scaling pullback. For count/TPM inputs these are
transformed-expression velocities, **not raw count derivatives**. Omitted PCA
directions are not inferred.

`circular_coordinate(X_new)` uses local interpolation. Unsupported queries
raise by default. `allow_extrapolation=True, return_diagnostics=True` returns
the estimate plus support/concentration flags explicitly.

`simulate(seeds=None, duration=None, steps=256)` takes seeds in ORIGINAL feature
space and returns `(trajectory,times)`: `[steps+1,seeds,d]`, `[steps+1]`.
Default seeds lie on the fitted loop. `baseline=True` compares baseline dynamics
under the same integration convention.

`write_anndata(adata, inplace=False)` checks identity/order and returns a copy
with `obs['cell_donut_theta']`, `obsm['X_cell_donut']` and
`obsm['cell_donut_velocity']`, plus JSON config/diagnostics in uns.

`result.save(directory)` writes portable arrays in `result.npz` and metadata in
`run.json`. No executable pickles. This is not a model checkpoint; fitted-model
save/load/resume are not yet implemented.

## Sampling

`sampling_design="natural"` declares constant-flux sampling assumptions.
In density-speed mode, `unknown` warns that speed reflects observed density and
`stratified` requires positive `sample_weights` for velocity fitting. Constant-speed
mode permits stratified inputs because its clock is chosen, not inferred.
`fit_coordinates` is also available. Weights are inverse-selection importance weights
supplied from external knowledge, not estimated from expression alone.
