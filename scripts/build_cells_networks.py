#!/usr/bin/env python3
"""Build the stored single-cell networks that ``netgamut.cells`` downloads.

Each entry in ``src/netgamut/cells/catalog.json`` names an AnnData file
(``source``), the embedding to build from and the annotation columns to keep.
This downloads that file, builds the kNN network the way Scanpy's
``sc.pp.neighbors`` does, and writes three files per dataset::

    <out>/<name>/links.csv.gz            undirected: source,target,weight, each link once
    <out>/<name>/links-directed.csv.gz   each cell's own neighbours, before symmetrising
    <out>/<name>/nodes.csv.gz            node,obs_name,<annotation columns>

The files go to ``single-cell/`` in mapequation/netgamut-networks, from where
``netgamut.cells`` fetches them; ``--update-catalog`` writes the node and link
counts back into the catalog. Needs AnnData and SciPy, which the package does
not::

    uv run --with anndata --with scipy python scripts/build_cells_networks.py OUT
    uv run --with anndata --with scipy python scripts/build_cells_networks.py OUT \\
        --only tabula-sapiens-kidney --update-catalog

The construction, for ``k`` neighbours counting the cell itself (Scanpy's
``n_neighbors``, 15 by default):

* exact Euclidean kNN in the embedding (Scanpy's ``transformer="sklearn"``;
  its default switches to approximate search above a few thousand cells);
* UMAP's fuzzy memberships, ``smooth_knn_dist`` and
  ``compute_membership_strengths`` with UMAP's constants: per cell, distances
  are shifted by the distance to the nearest other cell and scaled by a
  bandwidth found by bisection, so each cell's memberships sum to ``log2(k)``.
  This is the directed network;
* the fuzzy union ``A + Aᵀ - A∘Aᵀ``: Scanpy's ``obsp["connectivities"]``.

The weights agree with Scanpy's to float32 precision; ``tests/test_cells.py``
pins that against numbers Scanpy computed. Files are gzipped without a
timestamp, so a rebuild of an unchanged dataset is byte for byte the same.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

CATALOG = ROOT / "src" / "netgamut" / "cells" / "catalog.json"

#: UMAP's bisection: iterations, tolerance on the membership sum, and the
#: smallest bandwidth allowed, as a fraction of the mean neighbour distance.
_N_ITER = 64
_TOLERANCE = 1e-5
_MIN_SCALE = 1e-3


# -- the construction -------------------------------------------------------
def nearest_neighbors(points: Any, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Each point's *k* nearest points, itself first at distance 0, as ``(indices, distances)``."""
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
    for row in np.flatnonzero(indices[:, 0] != np.arange(n)):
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
    rho = np.where(has_positive, distances[np.arange(n), np.argmax(positive, axis=1)], 0.0)

    shifted = distances[:, 1:] - rho[:, None]
    low, high, mid = np.zeros(n), np.full(n, np.inf), np.ones(n)
    active = np.ones(n, dtype=bool)
    for _ in range(_N_ITER):
        rows = np.flatnonzero(active)
        if rows.size == 0:
            break
        gap = shifted[rows]
        with np.errstate(over="ignore"):
            total = np.where(gap > 0, np.exp(-(gap / mid[rows, None])), 1.0).sum(axis=1)
        done = np.abs(total - target) < _TOLERANCE
        active[rows[done]] = False
        rows, total = rows[~done], total[~done]
        shrink, grow = rows[total > target], rows[total <= target]
        high[shrink] = mid[shrink]
        mid[shrink] = (low[shrink] + high[shrink]) / 2.0
        low[grow] = mid[grow]
        mid[grow] = np.where(np.isinf(high[grow]), mid[grow] * 2.0, (low[grow] + high[grow]) / 2.0)

    floor = np.where(has_positive, distances.mean(axis=1), distances.mean()) * _MIN_SCALE
    return np.maximum(mid, floor), rho


def memberships(indices: np.ndarray, distances: np.ndarray) -> Any:
    """UMAP's fuzzy memberships as a directed sparse matrix, self-links removed."""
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
    union = (matrix + transpose - matrix.multiply(transpose)).tocsr()
    union.eliminate_zeros()
    return union


# -- reading and writing ------------------------------------------------------
def _read(path: Path, embedding: str) -> tuple[np.ndarray, Any]:
    """The embedding and the ``obs`` table, without loading the expression matrix."""
    import anndata

    with warnings.catch_warnings():
        # Older files keep the neighbour graph in uns, and AnnData warns as it
        # moves it; that graph is not read here.
        warnings.simplefilter("ignore", FutureWarning)
        adata = anndata.read_h5ad(path, backed="r")
    try:
        points = np.asarray(adata.obsm[embedding], dtype=np.float64)
        obs = adata.obs.copy()
    finally:
        adata.file.close()
    return points, obs


def _write_gzip(path: Path, rows: Any, header: tuple[str, ...]) -> None:
    """A gzipped CSV with no timestamp in its header, so rebuilds are identical."""
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as handle:
        handle.write(text.getvalue().encode("utf-8"))


def _links(matrix: Any) -> list[tuple[int, int, str]]:
    coo = matrix.tocoo()
    order = np.lexsort((coo.col, coo.row))
    return [
        (int(source), int(target), f"{float(weight):.7g}")
        for source, target, weight in zip(
            coo.row[order], coo.col[order], coo.data[order], strict=True
        )
    ]


def _annotation(value: Any) -> str:
    text = "" if value is None else str(value)
    return "" if text in {"nan", "NaN", "None"} else text


def build(entry: dict[str, Any], h5ad: Path, out: Path, k: int) -> dict[str, int]:
    """Write one dataset's three files; returns its node and link counts."""
    from scipy.sparse import triu

    points, obs = _read(h5ad, entry["embedding"])
    graph = memberships(*nearest_neighbors(points, k))
    undirected = _links(triu(symmetrize(graph), k=1))
    directed = _links(graph)

    target = out / entry["name"]
    _write_gzip(target / "links.csv.gz", undirected, ("source", "target", "weight"))
    _write_gzip(target / "links-directed.csv.gz", directed, ("source", "target", "weight"))

    columns = [column for column in entry["columns"] if column in obs.columns]
    missing = sorted(set(entry["columns"]) - set(columns))
    if missing:
        raise KeyError(f"{entry['name']}: no obs column {', '.join(missing)} in {h5ad.name}")
    values = [[_annotation(item) for item in obs[column].tolist()] for column in columns]
    names = [str(item) for item in obs.index]
    _write_gzip(
        target / "nodes.csv.gz",
        ((node, name, *(column[node] for column in values)) for node, name in enumerate(names)),
        ("node", "obs_name", *columns),
    )
    return {"nodes": len(names), "edges": len(undirected), "edges_directed": len(directed)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out", type=Path, help="directory to write <name>/*.csv.gz into")
    parser.add_argument("--only", nargs="*", help="build only these entries")
    parser.add_argument("--k", type=int, default=15, help="neighbours per cell, itself included")
    parser.add_argument("--update-catalog", action="store_true", help="write the counts back")
    args = parser.parse_args(argv)

    from netgamut._core.cache import dataset_dir
    from netgamut._core.download import download

    catalog = json.loads(CATALOG.read_text())
    for entry in catalog["datasets"]:
        if args.only and entry["name"] not in args.only:
            continue
        source = entry["source"]
        h5ad = dataset_dir("cells", entry["name"]) / source["name"]
        download(source["url"], h5ad, progress=True)
        counts = build(entry, h5ad, args.out, args.k)
        entry.update(counts)
        print(f"{entry['name']}: {counts['nodes']:,} cells, {counts['edges']:,} links")
        for path in sorted((args.out / entry["name"]).glob("*.csv.gz")):
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            print(f"  {digest}  {path.relative_to(args.out)}  ({path.stat().st_size:,} bytes)")

    if args.update_catalog:
        CATALOG.write_text(json.dumps(catalog, indent=2, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
