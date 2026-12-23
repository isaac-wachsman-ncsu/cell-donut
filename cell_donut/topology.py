"""Spectral Rips persistence and integer-cocycle harmonic coordinates.

Damrich, Berens & Kobak (NeurIPS 2024), Eq. 6; de Silva &
Vejdemo-Johansson (2009), Sections 2.4-2.6. See docs/mathematics.md.
"""

import warnings
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import lsqr
from sklearn.neighbors import NearestNeighbors

from .data import matrix


@dataclass(frozen=True)
class TopologyConfig:
    knn: int = 15
    corrected: bool = True
    max_points: int = 400
    prime: int = 47
    cocycle_rank: int = 0
    scale_fraction: float = 0.5
    edge_weighting: str = "density"  # density or uniform
    threshold: float | None = None


def neighbor_graph(X, knn):
    n = len(X)
    if not isinstance(knn, (int, np.integer)) or not 1 <= knn < n:
        raise ValueError(f"knn must be an integer between 1 and {n - 1}.")
    neighbors = (
        NearestNeighbors(n_neighbors=knn + 1)
        .fit(X)
        .kneighbors(X, return_distance=False)
    )
    A = np.zeros((n, n))
    for i, row in enumerate(neighbors):
        row = row[row != i][:knn]  # repeated points need not place self first
        A[i, row] = 1
    return np.maximum(A, A.T)


def spectral_resistance(X, knn=15, corrected=True):
    """Return (squared resistance distance, adjacency), normalized by its median.

    Corrected resistance is computed as squared Euclidean distance in the
    normalized-Laplacian spectral embedding, exactly as Eq. 6 in Damrich et al.
    Disconnected graphs raise; artificial cross-component distances are never used.
    """
    A = neighbor_graph(np.asarray(X, float), knn)
    components, _ = connected_components(sparse.csr_matrix(A))
    if components != 1:
        raise ValueError(
            f"kNN graph has {components} components. Increase knn or analyze populations separately."
        )
    deg = A.sum(axis=1)
    L = np.eye(len(A)) - A / np.sqrt(deg[:, None] * deg[None, :])
    eigenvalues, U = eigh(L, check_finite=False)
    lam = eigenvalues[1:]
    if np.any(lam <= 1e-12):
        raise ValueError(
            "Graph has a numerically unresolved spectral gap; increase knn."
        )
    factors = (1 - lam) / np.sqrt(lam) if corrected else 1 / np.sqrt(lam)
    E = U[:, 1:] * factors[None, :] / np.sqrt(deg[:, None])
    norm = np.sum(E * E, axis=1)
    D = np.maximum(norm[:, None] + norm[None, :] - 2 * E @ E.T, 0)
    np.fill_diagonal(D, 0)
    positive = D[np.triu_indices(len(D), 1)]
    scale = float(np.median(positive))
    if scale <= 1e-15:
        raise ValueError(
            "Spectral distances are degenerate; reduce knn or inspect duplicate points."
        )
    return D / scale, A


@dataclass
class PersistenceResult:
    """Inspectable even when no class/scale gives valid circular coordinates."""

    landmark_indices: np.ndarray
    distance: np.ndarray
    adjacency: np.ndarray
    diagrams: list
    cocycles: list


@dataclass
class TopologyResult:
    landmark_indices: np.ndarray
    distance: np.ndarray
    adjacency: np.ndarray
    diagrams: list
    selected_index: int
    interval: tuple
    epsilon: float
    theta: np.ndarray
    edges: np.ndarray
    integer_cocycle: np.ndarray
    harmonic_cocycle: np.ndarray
    diagnostics: dict


def _is_prime(n):
    return (
        isinstance(n, int) and n >= 2 and all(n % k for k in range(2, int(n**0.5) + 1))
    )


def compute_persistence(X, config=TopologyConfig(), seed=0):
    """Compute spectral distances/diagrams before choosing a class or scale.

    X is an already chosen fit-space representation. No normalization, class
    selection, integer lifting, or harmonic smoothing is performed here.
    """
    from ripser import ripser

    X = matrix(X)
    c = config
    if (
        c.max_points < 8
        or not 0 < c.scale_fraction < 1
        or not _is_prime(c.prime)
        or c.prime > 46337
    ):
        raise ValueError(
            "Require max_points>=8, 0<scale_fraction<1, and a prime field <=46337."
        )
    if c.edge_weighting not in {"density", "uniform"}:
        raise ValueError("edge_weighting must be density or uniform.")
    indices = np.sort(
        np.random.default_rng(seed).choice(
            len(X), min(len(X), c.max_points), replace=False
        )
    )
    D, A = spectral_resistance(X[indices], c.knn, c.corrected)
    kw = {} if c.threshold is None else {"thresh": c.threshold}
    persistence = ripser(
        D, distance_matrix=True, maxdim=1, coeff=c.prime, do_cocycles=True, **kw
    )
    return PersistenceResult(
        indices, D, A, persistence["dgms"], persistence["cocycles"]
    )


def fit_topology(X, config=TopologyConfig(), seed=0):
    """Discover a persistent H1 class on reproducibly sampled landmarks.

    Returned theta is on landmarks. The pipeline extends it locally to other
    cells; this extension is reported separately from persistent cohomology.
    For diagrams before a possible class/scale failure, use compute_persistence.
    """
    c = config
    computed = compute_persistence(X, config, seed)
    indices, D, A = computed.landmark_indices, computed.distance, computed.adjacency
    persistence = {"dgms": computed.diagrams, "cocycles": computed.cocycles}
    dgm = persistence["dgms"][1]
    order = np.argsort(-(dgm[:, 1] - dgm[:, 0]), kind="stable")
    if not 0 <= c.cocycle_rank < len(order):
        raise ValueError(
            "Requested H1 rank is unavailable; inspect persistence or change graph/preprocessing."
        )
    chosen = int(order[c.cocycle_rank])
    birth, death = map(float, dgm[chosen])
    if not np.isfinite(death):
        raise ValueError(
            "Selected H1 class has a censored death; increase threshold to resolve its lifetime."
        )
    eps = birth + c.scale_fraction * (death - birth)
    # Match Ripser's float32 filtration precision at scale boundaries.
    adj = D.astype(np.float32) <= eps
    np.fill_diagonal(adj, False)
    n_components, _ = connected_components(sparse.csr_matrix(adj))
    if n_components != 1:
        raise ValueError(
            "Selected Rips complex is disconnected; increase scale_fraction within the lifetime."
        )
    i, j = np.where(np.triu(adj, 1))
    edge_ids = np.full(D.shape, -1, dtype=int)
    edge_ids[i, j] = np.arange(len(i))
    alpha = np.zeros(len(i), dtype=np.int64)
    for u, v, val in persistence["cocycles"][1][chosen]:
        u, v, val = int(u), int(v), int(val)
        val = val if val <= c.prime // 2 else val - c.prime
        if u > v:
            u, v, val = v, u, -val
        if edge_ids[u, v] >= 0:
            alpha[edge_ids[u, v]] = val
    cochain = np.zeros(D.shape, dtype=np.int64)
    cochain[i, j] = alpha
    triangles = 0
    for u in range(len(D)):
        ns = np.flatnonzero(adj[u] & (np.arange(len(D)) > u))
        for v in ns:
            ws = ns[(ns > v) & adj[v, ns]]
            triangles += len(ws)
            if np.any(cochain[v, ws] - cochain[u, ws] + cochain[u, v] != 0):
                raise ValueError(
                    "Centered integer lift is not a cocycle on triangles; change prime/class/scale. No invalid angles were returned."
                )
    if not np.any(alpha):
        raise ValueError(
            "Selected class restricts to zero on this complex; choose another scale."
        )
    incidence = sparse.csr_matrix(
        (
            np.r_[-np.ones(len(i)), np.ones(len(i))],
            (np.r_[np.arange(len(i)), np.arange(len(i))], np.r_[i, j]),
        ),
        shape=(len(i), len(D)),
    )
    degree = adj.sum(axis=1)
    weights = (
        1 / (degree[i] + degree[j])
        if c.edge_weighting == "density"
        else np.ones(len(i))
    )
    root = np.sqrt(weights)  # sum w_e residual_e^2, not sum w_e^2 residual_e^2
    solved = lsqr(
        sparse.diags(root) @ incidence,
        -root * alpha,
        atol=1e-10,
        btol=1e-10,
        iter_lim=10 * len(D),
    )
    if solved[1] not in {1, 2, 4, 5}:
        raise ValueError(
            f"Harmonic smoothing failed to converge (LSQR status {solved[1]})."
        )
    potential = solved[0]
    harmonic = alpha + incidence @ potential
    energy = float(np.sum(weights * harmonic**2))
    if energy < 1e-12:
        raise ValueError(
            "Lift is cohomologically trivial; choose a different class or scale."
        )
    theta = np.mod(2 * np.pi * (potential - potential[0]), 2 * np.pi)
    lifetimes = np.sort(dgm[:, 1] - dgm[:, 0])[::-1]
    dominance = (
        float(lifetimes[0] / max(lifetimes[1], 1e-12))
        if len(lifetimes) > 1
        else float("inf")
    )
    if c.cocycle_rank == 0 and dominance < 2:
        warnings.warn(
            "No strongly dominant H1 class; inspect persistence and sensitivity before trusting a single loop.",
            UserWarning,
        )
    return TopologyResult(
        indices,
        D,
        A,
        persistence["dgms"],
        chosen,
        (birth, death),
        eps,
        theta,
        np.column_stack([i, j]),
        alpha,
        harmonic,
        {
            "dominance_ratio": dominance,
            "triangles_checked": triangles,
            "harmonic_energy": energy,
            "rips_edges": len(i),
            "components": n_components,
            "integer_lift_valid": True,
            "lsqr_status": int(solved[1]),
        },
    )
