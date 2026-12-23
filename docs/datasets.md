# Dataset identity and loading

Downloads are explicit and cached outside the source tree by convention. The
loaders return expression, cell IDs, gene names, evaluation labels and source
metadata with SHA-256 checksums. Labels are not supplied to fit.

## Synthetic

`synthetic_cycle` produces a noisy ellipse embedded in arbitrary dimension.
Its known angular density is (1+a*cos(theta))/(2*pi), with 0<=a<1. Ground truth
has dtheta/dt=2*pi/(T*(1+a*cos(theta))). No measurement-noise derivative is
added to velocity. Vary dimensions, noise, density imbalance and seed.

The existing mechanistic oscillator and data are preserved in
`legacy_examples/cellcycle_model.py` and `datasets/synthetic/`. Tellurium remains
an optional legacy dependency, not part of the clean pipeline's installation.

## mESC / E-MTAB-2805

The initial public fixture is the **unperturbed 288-cell TPM matrix** distributed
by Cyclum at source revision `4bd7f136680108d28e4d07e627cda7cd4a242e64`:

https://github.com/KChen-lab/Cyclum/tree/4bd7f136680108d28e4d07e627cda7cd4a242e64/old-version/data/mESC

Primary experiment: https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-2805

```python
from cell_donut.datasets import load_mesc
from cell_donut import CellDonut, PipelineConfig, PreprocessConfig, TopologyConfig

data = load_mesc(download=True)  # first download is about 85 MB
config = PipelineConfig(
    preprocessing=PreprocessConfig(input_kind="tpm", n_components=5, max_features=1000),
    topology=TopologyConfig(knn=10, scale_fraction=.85))
model = CellDonut(config).fit_coordinates(data.X)
```

Some literature examples use 279 cells after quality filtering. We do not
silently invent that filtering or equate those variants. All 288 cells and
38,293 features are loaded before declared preprocessing. Cells were sorted
into stages; empirical stage proportions do not estimate natural residence
times. Start with topology/ordering, not biological speed fitting.

Optional exploratory gene annotation in the recorded larger search used
Cyclum's `data/MGI-cell-cycle-0007049.txt` from the same source revision. Its
trailing tabs require explicit field parsing; 1507 genes matched the fixture.
This restriction did not establish a robust real-data solution.

## scEU-seq / RPE1-FUCCI / GSE128365

Source: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE128365

The initial fixture is Dynamo's public `rpe1.h5ad`, Figshare file **47439641**:
https://api.figshare.com/v2/file/download/47439641

Loader reference:
https://dynamo-release.readthedocs.io/en/latest/api/reference/dynamo.sample_data.scEU_seq_rpe1.html

The observed file contains 5422 cells and 11848 genes, with 3058 Pulse and 2364
Chase cells. Download size is approximately 519 MB. The loader selects **Pulse**
by default, verifies on ten rows that X equals sl+su+ul+uu (total RNA counts),
and retains FUCCI relative-position labels for evaluation only.

```python
from cell_donut.datasets import load_sceu
data = load_sceu(download=True, experiment="Pulse")
config = PipelineConfig(
    preprocessing=PreprocessConfig(input_kind="counts", n_components=5, max_features=1000),
    topology=TopologyConfig(knn=15, scale_fraction=.85))
model = CellDonut(config).fit_coordinates(data.X)
```

Annotations named `time` measure RNA-labeling pulse/chase duration, **not**
elapsed progression around the cell cycle. They must not automatically become
temporal anchors. The observational density still requires a sampling-design
assessment before interpreting inferred speed biologically.

## Reproduce exploratory checks

```bash
python benchmarks/run_synthetic.py
python benchmarks/run_synthetic.py --neural
python benchmarks/run_mechanistic.py
python benchmarks/run_public.py mesc --download
python benchmarks/run_public.py sceu --download
```

The real-data script uses all mESC cells and an explicit random 1200-cell scEU
subset (seed 0), with at most 400 topology landmarks. These are **exploratory**
preprocessing settings, not validated optimal recipes. Report failures and weak
persistence alongside successful executions. See validation.md.
