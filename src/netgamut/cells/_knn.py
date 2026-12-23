"""The k-nearest-neighbour graph of a cell embedding, weighted the way Scanpy weights it.

Single-cell analysis clusters cells on a kNN graph built from a low-dimensional
embedding (PCA, or a learned one such as scVI). Scanpy's ``sc.pp.neighbors``
is the de facto standard: it takes each cell's ``k`` nearest neighbours,
itself included, and turns the distances into UMAP's fuzzy set memberships.
This reimplements that construction with NumPy and SciPy alone, so the
networks here match what a Scanpy user would build, without the dependency:

* :func:`nearest_neighbors` is the exact search (Scanpy's ``transformer="sklearn"``);
  Scanpy's default switches to approximate search above a few thousand cells,
  which is faster but not reproducible across versions.
* :func:`memberships` is UMAP's ``smooth_knn_dist`` and
  ``compute_membership_strengths``: per cell, distances are shifted by the
  distance to the nearest other cell (``rho``) and scaled by a bandwidth
  (``sigma``) found by bisection, so that every cell's memberships sum to
  ``log2(k)``. The result is directed: cell ``i`` names its own neighbours.
* :func:`symmetrize` is UMAP's fuzzy union ``A + Aᵀ - A∘Aᵀ``, which is
  Scanpy's ``obsp["connectivities"]``.

The constants are UMAP's, so the weights agree with Scanpy's to float32
precision.
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["memberships", "nearest_neighbors", "symmetrize"]

#: UMAP's bisection: iterations, tolerance on the membership sum, and the
#: smallest bandwidth allowed, as a fraction of the mean neighbour distance.
_N_ITER = 64
_TOLERANCE = 1e-5
_MIN_SCALE = 1e-3


def nearest_neighbors(points: Any, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Each point's *k* nearest points by Euclidean distance, itself first.

    Returns ``(indices, distances)``, both ``(n, k)``, sorted by distance, with
    column 0 the point itself at distance 0 -- the layout Scanpy and UMAP
    expect, where *k* counts the point. Exact, using a k-d tree.

    Raises:
        ValueError: *k* is below 2 or above the number of points.
    """
    from scipy.spatial import cKDTree

    data = np.ascontiguousarray(points, dtype=np.float64)
    n = data.shape[0]
    if not 2 <= k <= n:
        raise ValueError(f"k must be between 2 and the number of points ({n}), got {k}.")
    distances, indices = cKDTree(data).query(data, k=k, workers=-1)
    indices = np.asarray(indices, dtype=np.int64)
    distances = np.asarray(distances, dtype=np.float64)

    # A point with exact duplicates may be listed after one of them. Put it
    # first, as UMAP assumes; with more than k-1 duplicates it replaces one.
    rows = np.arange(n)
    misplaced = np.flatnonzero(indices[:, 0] != rows)
    for row in misplaced:
        where = np.flatnonzero(indices[row] == row)
        position = int(where[0]) if where.size else k - 1
        indices[row, 1 : position + 1] = indices[row, :position].copy()
        distances[row, 1 : position + 1] = distances[row, :position].copy()
        indices[row, 0] = row
        distances[row, 0] = 0.0
    return indices, distances


def _bandwidths(distances: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """UMAP's ``smooth_knn_dist`` with ``local_connectivity=1``: ``(sigma, rho)`` per row."""
    n, k = distances.shape
    target = np.log2(k)

    positive = distances > 0
    has_positive = positive.any(axis=1)
    first = np.argmax(positive, axis=1)
    rho = np.where(has_positive, distances[np.arange(n), first], 0.0)

    shifted = distances[:, 1:] - rho[:, None]
    low = np.zeros(n)
    high = np.full(n, np.inf)
    mid = np.ones(n)
    active = np.ones(n, dtype=bool)
    for _ in range(_N_ITER):
        rows = np.flatnonzero(active)
        if rows.size == 0:
            break
        gap = shifted[rows]
        with np.errstate(over="ignore"):
            terms = np.where(gap > 0, np.exp(-(gap / mid[rows, None])), 1.0)
        total = terms.sum(axis=1)
        done = np.abs(total - target) < _TOLERANCE
        active[rows[done]] = False

        rows, total = rows[~done], total[~done]
        over = total > target
        shrink, grow = rows[over], rows[~over]
        high[shrink] = mid[shrink]
        mid[shrink] = (low[shrink] + high[shrink]) / 2.0
        low[grow] = mid[grow]
        unbounded = np.isinf(high[grow])
        mid[grow] = np.where(unbounded, mid[grow] * 2.0, (low[grow] + high[grow]) / 2.0)

    floor = np.where(has_positive, distances.mean(axis=1), distances.mean()) * _MIN_SCALE
    sigma = np.maximum(mid, floor)
    return sigma, rho


def memberships(indices: np.ndarray, distances: np.ndarray) -> Any:
    """UMAP's fuzzy memberships as a directed sparse matrix, self-links removed.

    Row ``i`` holds cell ``i``'s weights to its ``k - 1`` neighbours, each in
    ``(0, 1]``, the nearest at exactly 1.
    """
    from scipy.sparse import csr_matrix

    n, k = indices.shape
    sigma, rho = _bandwidths(distances)
    gap = distances - rho[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        values = np.exp(-(gap / sigma[:, None]))
    values = np.where((gap <= 0) | (sigma[:, None] == 0), 1.0, values)
    rows = np.repeat(np.arange(n), k)
    keep = indices.ravel() != rows
    matrix = csr_matrix((values.ravel()[keep], (rows[keep], indices.ravel()[keep])), shape=(n, n))
    matrix.eliminate_zeros()
    return matrix


def symmetrize(matrix: Any) -> Any:
    """UMAP's fuzzy union ``A + Aᵀ - A∘Aᵀ``: Scanpy's ``connectivities``."""
    transpose = matrix.T.tocsr()
    union = matrix + transpose - matrix.multiply(transpose)
    union = union.tocsr()
    union.eliminate_zeros()
    return union
