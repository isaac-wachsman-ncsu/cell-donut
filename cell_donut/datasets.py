"""Small ground-truth benchmark; public-data download recipes live in docs/datasets.md."""

import csv
import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class SyntheticCycle:
    X: np.ndarray
    theta: np.ndarray
    velocity: np.ndarray
    period: float


def synthetic_cycle(
    n_cells=300, n_features=12, noise=0.03, density_modulation=0.6, seed=0, period=1.0
):
    """Embedded ellipse sampled with p(theta)=(1+a*cos(theta))/(2*pi).

    Ground truth obeys inverse density exactly on the noiseless orbit. Noise
    changes observations only; velocity remains the latent orbit derivative.
    """
    if (
        n_cells < 8
        or n_features < 2
        or noise < 0
        or not 0 <= density_modulation < 1
        or period <= 0
    ):
        raise ValueError("Invalid synthetic cycle parameters.")
    rng = np.random.default_rng(seed)
    theta = []
    while len(theta) < n_cells:
        proposal = rng.uniform(0, 2 * np.pi, n_cells)
        keep = rng.uniform(size=n_cells) < (
            1 + density_modulation * np.cos(proposal)
        ) / (1 + density_modulation)
        theta.extend(proposal[keep].tolist())
    theta = np.asarray(theta[:n_cells])
    basis, _ = np.linalg.qr(rng.normal(size=(n_features, 2)))
    points = np.column_stack([np.cos(theta), 0.8 * np.sin(theta)]) @ basis.T
    speed = 2 * np.pi / (period * (1 + density_modulation * np.cos(theta)))
    velocity = (
        np.column_stack([-np.sin(theta), 0.8 * np.cos(theta)])
        @ basis.T
        * speed[:, None]
    )
    return SyntheticCycle(
        points + noise * rng.normal(size=points.shape), theta, velocity, period
    )


@dataclass
class ExpressionDataset:
    X: object
    cell_ids: np.ndarray
    genes: np.ndarray
    labels: np.ndarray | None
    metadata: dict


def _download(url, destination):
    """Explicit public download; atomic replacement prevents partial cache hits."""
    import shutil

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists() or destination.stat().st_size == 0:
        temporary = destination.with_suffix(destination.suffix + ".partial")
        try:
            with (
                urllib.request.urlopen(url, timeout=60) as src,
                temporary.open("wb") as out,
            ):
                if getattr(src, "status", 200) != 200:
                    raise IOError("Server did not return a complete download.")
                shutil.copyfileobj(src, out)
            if temporary.stat().st_size == 0:
                raise IOError("Server returned an empty file.")
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
    return destination


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_mesc(cache="data_cache/mesc", *, download=False):
    """Unperturbed 288-cell TPM benchmark from a pinned Cyclum source revision.

    No hidden quality filtering or conversion to a 279-cell variant. Requires
    explicit download=True on the first call. This is stage-stratified data.
    """
    cache = Path(cache)
    revision = "4bd7f136680108d28e4d07e627cda7cd4a242e64"
    base = f"https://raw.githubusercontent.com/KChen-lab/Cyclum/{revision}/old-version/data/mESC/"
    filenames = ["mesc-tpm-value.bin", "mesc-tpm-name.txt", "mesc-tpm-label.txt"]
    files = []
    for name in filenames:
        path = cache / name
        if download:
            _download(base + name, path)
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}; pass download=True to fetch public benchmark files."
            )
        files.append(path)
    raw = files[0].read_bytes()
    nrow, ncol = int.from_bytes(raw[:4], "little"), int.from_bytes(raw[4:8], "little")
    values = np.frombuffer(raw[8:], dtype="<f8").reshape(nrow, ncol).T.copy()
    names = files[1].read_text().splitlines()
    genes, ids = np.array(names[0].split("\t")), np.array(names[1].split("\t"))
    label_rows = list(csv.reader(files[2].read_text().splitlines(), delimiter="\t"))
    if label_rows[0][1:] != ids.tolist():
        raise ValueError("mESC labels do not match expression cell order.")
    labels = np.array(label_rows[1][1:])
    if values.shape != (len(ids), len(genes)):
        raise ValueError("mESC feature/cell metadata do not match matrix dimensions.")
    metadata = {
        "accession": "E-MTAB-2805",
        "source_revision": revision,
        "input_kind": "tpm",
        "sampling_design": "stratified",
        "shape": list(values.shape),
        "sha256": {p.name: _sha256(p) for p in files},
    }
    return ExpressionDataset(values, ids, genes, labels, metadata)


def load_sceu(path="data_cache/rpe1.h5ad", *, download=False, experiment="Pulse"):
    """Load total RNA counts from the public Dynamo RPE1 scEU-seq snapshot.

    The downloaded file has 5422 cells; default selects Pulse. X is verified
    against sl+su+ul+uu on a sample, and no inferred phase is used in fitting.
    Annotation time is RNA-labeling duration, not cell-cycle elapsed time.
    """
    import anndata as ad
    from scipy import sparse

    path = Path(path)
    url = "https://api.figshare.com/v2/file/download/47439641"
    if download:
        _download(url, path)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}; pass download=True to fetch scEU data."
        )
    a = ad.read_h5ad(path, backed="r")
    try:
        if not all(k in a.layers for k in ("sl", "su", "ul", "uu")):
            raise ValueError("Expected scEU transcript layers are missing.")

        def read_rows(value, rows):
            selected = value[rows]
            return (
                selected.toarray()
                if sparse.issparse(selected)
                else np.asarray(selected)
            )

        sample = slice(0, min(10, len(a)))
        expected = sum(read_rows(a.layers[k], sample) for k in ("sl", "su", "ul", "uu"))
        if not np.allclose(read_rows(a.X, sample), expected):
            raise ValueError(
                "X is not total RNA counts in this file; select a verified matrix explicitly."
            )
        select = (
            np.arange(len(a))
            if experiment is None
            else np.flatnonzero(a.obs["exp_type"].astype(str).values == experiment)
        )
        if not len(select):
            raise ValueError(f"Unknown/empty experiment {experiment!r}.")
        X = a.X[select].copy()
        metadata = {
            "accession": "GSE128365",
            "url": url,
            "input_kind": "counts",
            "sampling_design": "unknown",
            "experiment": experiment,
            "shape": list(X.shape),
            "sha256": _sha256(path),
            "labeling_times": a.obs.iloc[select]["time"]
            .astype(str)
            .to_numpy()
            .tolist(),
        }
        labels = (
            a.obs.iloc[select]["Cell_cycle_relativePos"].astype(float).to_numpy()
            * 2
            * np.pi
        )
        return ExpressionDataset(
            X,
            np.asarray(a.obs_names[select]).astype(str),
            np.asarray(a.var_names).astype(str),
            labels,
            metadata,
        )
    finally:
        a.file.close()
