# Cell Donut

**Start with loop-following:** use `CellDonut(PipelineConfig.loop_following())`.
This chooses a simple constant ambient speed and attraction toward the loop.
The primary test is sustained circulation from observed cells, with little
drift and adequate support/coverage of the data. Physical speed and biological
phase accuracy are secondary checks. Spectral persistence and graph OT are retained.

See **[examples/02_loop_following.ipynb](examples/02_loop_following.ipynb)** for an
executed walkthrough that compares settings across seeds and selects a
configuration using these geometric criteria.

```python
from cell_donut import CellDonut, PipelineConfig
from cell_donut.plotting import plot_loop_following

model = CellDonut(PipelineConfig.loop_following()).fit(X)
plot_loop_following(model)               # observed-cell starts, several cycles
model.evaluate_loop_following()          # no physical-speed or label score
```

Recover a cell-cycle loop, circular coordinates, and cyclic velocities from a
cells-by-features matrix. The topology pipeline uses **corrected effective
resistance, persistence diagrams, integer cocycles, and harmonic smoothing**.

Version 0.2 provides an array-first `cell_donut` API. The earlier `velocity_ot`
package remains available for comparison; its old notebooks and experimental
outputs are isolated in `legacy_examples/`. This is a research implementation,
not a guarantee that every expression matrix contains an identifiable cycle.

## Install

```bash
pip install -e ".[train,singlecell,notebook,test]"
```

For a CPU-only PyTorch installation, install the appropriate CPU wheel from
[PyTorch](https://pytorch.org/get-started/locally/) before installing extras.
The base package can recover topology and baseline dynamics without PyTorch.

## Start with a reproducible example

```python
from cell_donut import CellDonut, synthetic_cycle
from cell_donut.plotting import plot_diagnostics

data = synthetic_cycle(n_cells=300, n_features=12, seed=0)
model = CellDonut().fit(data.X, sampling_design="natural")
result = model.result_

result.theta                    # [cells], radians in [0, 2*pi)
result.cycle.points             # [grid, fit_dimensions], recovered loop
result.velocity                 # [cells, fit_dimensions], fit units / time
result.topology.diagrams        # H0 and H1 persistence diagrams
result.transport.plan           # static entropic transport on landmarks
model.predict(data.X[:10])      # INPUT feature space -> FIT-space velocities
plot_diagnostics(model)         # six panels, same projection and coordinate space
result.save("runs/example")     # arrays + exact configuration and diagnostics
```

Run **[examples/01_pipeline.ipynb](examples/01_pipeline.ipynb)** for an executed,
visual walkthrough, including graph transport, neural training, ground-truth
checks, local prediction, and tuning. It runs without downloading real data.

## Declare expression units

```python
from cell_donut import PipelineConfig, PreprocessConfig

config = PipelineConfig(preprocessing=PreprocessConfig(input_kind="counts"))
model = CellDonut(config).fit_anndata(adata, layer="counts")
output = model.write_anndata(adata)  # returns a copy; explicit opt-in for inplace
```

Choose `counts`, `tpm`, `log`, or `coordinates`; values are never guessed.
Raw counts get library-size normalization and log1p; TPM gets log1p only.
Preprocessing is fitted once and reused at prediction. Feature names/order
must remain identical. See [the API contract](docs/api.md).

## Optional neural refinement

```python
from cell_donut import TrainingConfig

config = PipelineConfig(training=TrainingConfig(epochs=100, init_epochs=50))
model = CellDonut(config).fit(data.X, sampling_design="natural")
```

Graph OT is always computed and is used to warm-start the neural model when
training is enabled. The new model learns a positive, period-normalized speed
profile along the recovered curve, with an explicit off-curve attraction term.
`epochs=0` is a deliberate inspectable baseline, not a neural fit.

## Sampling and scientific interpretation

Inverse-density speed assumes steady closed-loop circulation with no sources,
sinks, growth correction, or biased sampling. A chosen period sets time units;
without measured timing these are relative units. Stage-sorted mESC data are
suitable for topology/order checks but require sampling correction before
interpreting density as residence time:

```python
model = CellDonut(config).fit_coordinates(X)
model.theta_                    # no speed assumption needed
model.topology_.diagrams
```

Unseen angles are local interpolations with support checks. Velocities away
from the observed loop are a modeling extension, not measured biological facts.

## Read next

- [Mathematics and every method change](docs/mathematics.md)
- [Input/output contract](docs/api.md)
- [Public datasets and reproducible loading](docs/datasets.md)
- [Stage-by-stage tuning](docs/tuning.md)
- [Validation and limitations](docs/validation.md)

```bash
python -m pytest -q
python benchmarks/run_synthetic.py
```
