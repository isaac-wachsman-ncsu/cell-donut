"""Array-first inputs. No inference of normalization from numerical values."""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from sklearn.decomposition import PCA


def matrix(value, name="X"):
    """Validate a dense or sparse cells-by-features matrix, without mutating it."""
    if sparse.issparse(value):
        if np.prod(value.shape) > 50_000_000:
            raise ValueError(
                "Dense conversion would exceed 50 million entries; subset genes/cells first."
            )
        value = value.toarray()
    a = np.asarray(value, dtype=np.float64)
    if a.ndim != 2 or min(a.shape) == 0 or not np.isfinite(a).all():
        raise ValueError(
            f"{name} must be a nonempty finite 2-D cells-by-features matrix."
        )
    return a.copy()


@dataclass(frozen=True)
class PreprocessConfig:
    input_kind: str = "coordinates"  # coordinates, counts, tpm, log
    n_components: int | None = 20
    max_features: int | None = 2000
    scale_genes: bool = False
    library_size: float = 10_000.0


class Preprocessor:
    """Store all feature selection and transformations for consistent prediction."""

    def __init__(self, config=PreprocessConfig(), seed=0):
        self.config, self.seed = config, seed

    def _expression(self, X):
        c = self.config
        if c.input_kind not in {"coordinates", "counts", "tpm", "log"}:
            raise ValueError("input_kind must be coordinates, counts, tpm, or log.")
        if c.input_kind in {"counts", "tpm"}:
            if np.any(X < 0):
                raise ValueError("Counts/TPM must be nonnegative.")
            if c.input_kind == "counts":
                totals = X.sum(axis=1)
                if np.any(totals <= 0) or c.library_size <= 0:
                    raise ValueError(
                        "Counts require positive cell totals and library_size."
                    )
                X = X * (c.library_size / totals)[:, None]
            X = np.log1p(X)
        return X

    def fit_transform(self, X):
        self.feature_names_in_ = (
            np.asarray(X.columns).astype(str) if hasattr(X, "columns") else None
        )
        X = matrix(X)
        if X.shape[0] < 8:
            raise ValueError("At least eight cells are required.")
        self.n_features_in_ = X.shape[1]
        Z = self._expression(X)
        c = self.config
        variance = Z.var(axis=0)
        selected = np.flatnonzero(variance > 1e-14)
        if len(selected) < 2:
            raise ValueError(
                "At least two varying features are required to recover a loop."
            )
        if c.max_features is not None:
            if c.max_features < 2:
                raise ValueError("max_features must be at least two.")
            selected = selected[
                np.argsort(-variance[selected], kind="stable")[: c.max_features]
            ]
        self.features_ = np.sort(selected)
        Z = Z[:, self.features_]
        self.mean_ = Z.mean(axis=0)
        self.scale_ = Z.std(axis=0) if c.scale_genes else np.ones(Z.shape[1])
        Z = (Z - self.mean_) / self.scale_
        self.pca_ = None
        if c.n_components is not None:
            if c.n_components < 2:
                raise ValueError("n_components must be at least two or None.")
            k = min(c.n_components, *Z.shape)
            if k < Z.shape[1]:
                self.pca_ = PCA(k, random_state=self.seed).fit(Z)
                Z = self.pca_.transform(Z)
        # One common scalar preserves geometry and gives comparable loss units.
        self.radius_ = float(np.sqrt(np.mean(np.sum(Z * Z, axis=1))))
        if self.radius_ <= 0:
            raise ValueError("Input has no spatial variation.")
        return Z / self.radius_

    def transform(self, X):
        if self.feature_names_in_ is not None and hasattr(X, "columns"):
            if not np.array_equal(
                np.asarray(X.columns).astype(str), self.feature_names_in_
            ):
                raise ValueError(
                    "DataFrame features must match training names and order."
                )
        Z = matrix(X)
        if Z.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} input features in their original order."
            )
        Z = (self._expression(Z)[:, self.features_] - self.mean_) / self.scale_
        if self.pca_ is not None:
            Z = self.pca_.transform(Z)
        return Z / self.radius_

    def inverse_points(self, Z):
        """Reconstruct selected features in transformed expression space, not raw counts."""
        Y = matrix(Z) * self.radius_
        if self.pca_ is not None:
            Y = self.pca_.inverse_transform(Y)
        return Y * self.scale_ + self.mean_

    def inverse_vectors(self, V):
        """Push fit-space vectors back to selected transformed features (no translation)."""
        V = matrix(V, "V") * self.radius_
        if self.pca_ is not None:
            V = V @ self.pca_.components_
        return V * self.scale_


def from_anndata(adata, *, layer=None, obsm=None):
    """Read an explicitly selected matrix. AnnData is never modified."""
    if layer is not None and obsm is not None:
        raise ValueError("Choose layer or obsm, not both.")
    value = (
        adata.obsm[obsm]
        if obsm is not None
        else adata.layers[layer]
        if layer is not None
        else adata.X
    )
    return matrix(value), np.asarray(adata.obs_names).astype(str)
