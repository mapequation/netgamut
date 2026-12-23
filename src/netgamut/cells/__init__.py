"""Single-cell kNN networks, built from annotated atlases.

Single-cell RNA sequencing is where community detection meets a large field
that uses it every day: cells are clustered on a graph that links each cell to
its nearest neighbours in an embedding of its gene expression, and the
clusters are read as cell types. This source curates annotated datasets and
builds that graph the way Scanpy's ``sc.pp.neighbors`` does, so the networks
are the ones a single-cell analysis would cluster::

    from netgamut import cells

    net = cells.load("tabula-sapiens-kidney")   # 11,376 cells, scVI embedding
    nodes = net.nodes()
    nodes["cell_type"]                # {0: 'kidney epithelial cell', ...}
    nodes.partition("cell_type")      # {0: 6, ...}, for AMI/NMI
    im = net.to_infomap(silent=True)

**The graph is a construction, so its recipe is part of the dataset.** Each
cell is linked to its ``k`` nearest neighbours (``k = 15`` counts the cell
itself, as in Scanpy) by Euclidean distance in the embedding the authors
published -- scVI for Tabula Sapiens -- and the links are weighted with UMAP's
fuzzy memberships, symmetrised by fuzzy union. Those are Scanpy's
``connectivities`` to float32 precision; the search is exact, as with Scanpy's
``transformer="sklearn"``. ``k``, the embedding and the direction are
arguments::

    cells.load("tabula-sapiens-lung", k=30)
    cells.load("tabula-sapiens-lung", embedding="X_pca")
    cells.load("tabula-sapiens-lung", directed=True)   # each cell's own neighbours

``directed=True`` keeps UMAP's memberships before the union, so a link runs
from a cell to the cells it chose. Flow on that graph is not symmetric, which
is information the undirected graph averages away.

**The first load needs the ``[cells]`` extra and is the expensive one.** It
downloads the ``.h5ad`` file -- the full expression matrix comes with it, from
2 MB to over 3 GB -- reads the embedding and the annotations, and writes
``edges.csv.gz`` and ``nodes.csv.gz`` into the cache. Every later load reads
those and imports neither AnnData nor SciPy. ``keep_h5ad=False`` deletes the
download once the network is written; another ``k`` or embedding then
downloads it again.

**Annotations are not ground truth for community structure.** A cell type is
an expert's call from marker genes, at a resolution the annotators chose, and
the same atlas ships several: ``cell_type`` (the Cell Ontology term),
``broad_cell_class`` and ``compartment`` for Tabula Sapiens. Which one a
partition agrees with is a finding about the resolution as much as about the
method; see :mod:`netgamut._core.nodes`.

Please cite the datasets you use; see ``Dataset.citations``.
"""

from __future__ import annotations

import csv
import gzip
import json
import os
import warnings
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

from .._core.cache import cache_dir, cache_info, clear_cache, set_cache_dir, sidecar_path
from .._core.cache import dataset_dir as _dataset_dir
from .._core.columns import Columns
from .._core.domains import DOMAINS
from .._core.download import DownloadError
from .._core.download import download as _download_file
from .._core.models import DataFile
from .._core.network import Network
from .._core.nodes import NodeTable
from ._catalog import Catalog, load_catalog, refresh
from ._models import DEFAULT_K, Dataset

__all__ = [
    "DEFAULT_K",
    "DOMAINS",
    "Catalog",
    "DataFile",
    "Dataset",
    "DownloadError",
    "cache_dir",
    "cache_info",
    "catalog",
    "clear_cache",
    "datasets",
    "describe",
    "domains",
    "info",
    "is_cached",
    "load",
    "node_table",
    "refresh",
    "search",
    "set_cache_dir",
]

SOURCE = "cells"
_EDGES = "edges.csv.gz"
_NODES = "nodes.csv.gz"
_META = "meta.json"
_INSTALL = 'pip install "netgamut[cells]"'
_WEIGHTED = Columns(weight=2, names=("source", "target", "weight"), delimiter=",")


def catalog(*, reload: bool = False) -> Catalog:
    """The curated catalog of single-cell datasets, vendored inside the package."""
    return load_catalog(reload=reload)


def datasets(domain: str | None = None) -> tuple[Dataset, ...]:
    """Every single-cell dataset, or just those in *domain*."""
    current = catalog()
    return current.search(domain=domain) if domain else current.datasets


def info(name: str) -> Dataset:
    """Metadata for one dataset. Never downloads anything."""
    return catalog().dataset(name)


def domains() -> dict[str, int]:
    """Dataset counts per normalised domain."""
    return catalog().domains()


def search(
    query: str = "",
    *,
    domain: str | None = None,
    directed: bool | None = None,
    max_nodes: int | None = None,
    min_nodes: int | None = None,
    max_edges: int | None = None,
    min_edges: int | None = None,
) -> tuple[Dataset, ...]:
    """Find single-cell datasets by name, description or domain.

    Edge counts are those of the default network, ``k = 15`` and undirected.
    """
    return catalog().search(
        query,
        domain=domain,
        directed=directed,
        max_nodes=max_nodes,
        min_nodes=min_nodes,
        max_edges=max_edges,
        min_edges=min_edges,
    )


def describe(name: str) -> str:
    """A readable metadata summary for one dataset, for printing."""
    dataset = info(name)
    lines = [dataset.name, "=" * len(dataset.name)]
    if dataset.title:
        lines.append(f"Title       {dataset.title}")
    lines.append(f"Domains     {', '.join(dataset.domains) or '-'}")
    if dataset.nodes is not None:
        lines.append(f"Cells       {dataset.nodes:,}")
    if dataset.edges is not None:
        lines.append(f"Links       {dataset.edges:,} (k = {DEFAULT_K}, undirected)")
    if dataset.embedding:
        others = [item for item in dataset.embeddings if item != dataset.embedding]
        tail = f"; also {', '.join(others)}" if others else ""
        lines.append(f"Embedding   {dataset.embedding}{tail}")
    if dataset.columns:
        lines.append(f"Annotations {', '.join(dataset.columns)}")
    if dataset.description:
        lines.append(f"Summary     {dataset.description[:400]}")
    lines.append(f"Page        {dataset.url}")
    artifact = dataset.primary_file
    if artifact is not None:
        lines.append(f"Download    {artifact.description or artifact.name}")
    if dataset.citations:
        lines.append("")
        lines.append("Source")
        for citation in dataset.citations:
            lines.append(f"  {citation[:200]}")
    if dataset.license:
        lines.append(f"License     {dataset.license}")
    return "\n".join(lines)


def _variant(embedding: str, k: int, directed: bool) -> str:
    """The cache directory name for one construction of the network."""
    return f"knn-{embedding}-k{k}" + ("-directed" if directed else "")


def _artifact(dataset: Dataset) -> tuple[DataFile, Path]:
    """The ``.h5ad`` download and where it is cached."""
    artifact = dataset.primary_file
    if artifact is None:  # pragma: no cover - every catalogued entry has one
        raise LookupError(f"{dataset.name!r} lists no downloadable file.")
    return artifact, _dataset_dir(SOURCE, dataset.name) / Path(artifact.name).name


def load(
    name: str,
    *,
    k: int = DEFAULT_K,
    embedding: str | None = None,
    directed: bool = False,
    keep_h5ad: bool = True,
    force: bool = False,
    progress: Callable[[int, int | None], None] | bool | None = None,
    max_bytes: int | None = None,
) -> Network:
    """Build the kNN network of *name* if it is not already cached, and return it.

    The first call for a dataset downloads its ``.h5ad`` file and needs the
    ``[cells]`` extra; the first call for each ``k``, *embedding* and
    *directed* builds that network and writes it to the cache. Later calls
    read plain CSV.

    Args:
        name: Entry name, case-insensitive.
        k: Neighbours per cell, the cell itself included, as Scanpy counts
            ``n_neighbors``. Each cell links to ``k - 1`` others.
        embedding: The ``obsm`` key to measure distances in; defaults to the
            one the catalog names (``Dataset.embedding``).
        directed: Return each cell's links to its own neighbours, weighted by
            UMAP's memberships before they are symmetrised.
        keep_h5ad: Keep the downloaded file once the network is written.
        force: Download and build again even if cached.
        max_bytes: Refuse a download larger than this.

    Raises:
        KeyError: No such dataset, or no such embedding in it.
        ImportError: The network must be built and AnnData or SciPy is missing.
        DownloadError: The transfer failed or exceeded *max_bytes*.
    """
    dataset = info(name)
    representation = embedding or dataset.embedding
    if dataset.embeddings and representation not in dataset.embeddings:
        raise KeyError(
            f"{dataset.name!r} has no embedding {representation!r}. "
            f"Available: {', '.join(dataset.embeddings)}."
        )
    base = _dataset_dir(SOURCE, dataset.name)
    variant = base / _variant(representation, k, directed)
    edges, meta_path = variant / _EDGES, variant / _META

    if force or not meta_path.is_file() or not (base / _NODES).is_file():
        source, h5ad = _artifact(dataset)
        _download_file(source.url, h5ad, force=force, progress=progress, max_bytes=max_bytes)
        _materialise(dataset, h5ad, base, variant, representation, k, directed)
        if not keep_h5ad:
            h5ad.unlink(missing_ok=True)
            sidecar_path(h5ad).unlink(missing_ok=True)

    meta = json.loads(meta_path.read_text())
    resolved = replace(dataset, directed=directed, edges=meta["edges"], nodes=meta["nodes"])
    artifact = DataFile(
        name=_EDGES,
        url=dataset.url,
        description=f"{dataset.name}: kNN graph, k = {k}, {representation}"
        + (", directed" if directed else ""),
    )
    return Network(
        dataset=resolved,
        file=artifact,
        archive_path=edges,
        source=SOURCE,
        columns=_WEIGHTED,
    )


def _read_annotated(dataset: Dataset, h5ad: Path, embedding: str) -> tuple[Any, Any]:
    """The embedding and the ``obs`` table, read without loading the expression matrix."""
    try:
        import anndata
        import numpy as np
    except ImportError as error:  # pragma: no cover - depends on install
        raise ImportError(
            f"Building {dataset.name!r} for the first time needs AnnData and SciPy. "
            f"Install them with `{_INSTALL}`. Once built, the network is read from "
            f"plain files and neither is needed."
        ) from error

    with warnings.catch_warnings():
        # Older files keep the neighbour graph in uns, and AnnData warns as it
        # moves it; that graph is not read here.
        warnings.simplefilter("ignore", FutureWarning)
        adata = anndata.read_h5ad(h5ad, backed="r")
    try:
        if embedding not in adata.obsm:
            raise KeyError(
                f"{h5ad.name} has no obsm[{embedding!r}]. "
                f"Available: {', '.join(adata.obsm.keys())}."
            )
        points = np.asarray(adata.obsm[embedding], dtype=np.float64)
        obs = adata.obs.copy()
    finally:
        if adata.file is not None:
            adata.file.close()
    return points, obs


def _materialise(
    dataset: Dataset,
    h5ad: Path,
    base: Path,
    variant: Path,
    embedding: str,
    k: int,
    directed: bool,
) -> None:
    """Build one network from the downloaded file and write it out as plain files.

    This is the only place AnnData and SciPy are imported. Files are written
    under temporary names and renamed into place, ``meta.json`` last, so an
    interrupted build is never mistaken for a finished one.
    """
    points, obs = _read_annotated(dataset, h5ad, embedding)

    import numpy as np
    from scipy.sparse import triu

    from ._knn import memberships, nearest_neighbors, symmetrize

    _write_nodes(dataset, obs, base / _NODES)

    indices, distances = nearest_neighbors(points, k)
    graph = memberships(indices, distances)
    if not directed:
        graph = triu(symmetrize(graph), k=1)
    graph = graph.tocoo()

    order = np.lexsort((graph.col, graph.row))
    rows = graph.row[order].tolist()
    cols = graph.col[order].tolist()
    weights = graph.data[order].tolist()

    variant.mkdir(parents=True, exist_ok=True)
    partial = variant / (_EDGES + ".part")
    with gzip.open(partial, "wt", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerows(
            (source, target, f"{weight:.7g}")
            for source, target, weight in zip(rows, cols, weights, strict=True)
        )
    os.replace(partial, variant / _EDGES)

    meta = {
        "dataset": dataset.name,
        "nodes": int(points.shape[0]),
        "edges": int(graph.nnz),
        "directed": directed,
        "k": k,
        "embedding": embedding,
        "weights": "umap fuzzy membership" + ("" if directed else ", fuzzy union"),
        "source_file": h5ad.name,
    }
    partial = variant / (_META + ".part")
    partial.write_text(json.dumps(meta, indent=2) + "\n")
    os.replace(partial, variant / _META)


def _write_nodes(dataset: Dataset, obs: Any, path: Path) -> None:
    """Write the catalogued annotation columns, one row per cell in file order."""
    columns = [column for column in dataset.columns if column in obs.columns]
    names = [str(item) for item in obs.index]
    values = [[_cell(item) for item in obs[column].tolist()] for column in columns]
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    with gzip.open(partial, "wt", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("node", "obs_name", *columns))
        for node, cell_name in enumerate(names):
            writer.writerow((node, cell_name, *(column[node] for column in values)))
    os.replace(partial, path)


def _cell(value: Any) -> str:
    """One annotation as text; missing values become empty."""
    if value is None:
        return ""
    text = str(value)
    return "" if text in {"nan", "NaN", "None"} else text


def node_table(network: Network) -> NodeTable:
    """Read a built dataset's per-cell annotations into the shared shape.

    Reads the ``nodes.csv.gz`` written at the first build, so it needs neither
    AnnData nor SciPy. ``obs_name`` is the cell's barcode or id in the
    ``.h5ad`` file, for joining back to the expression data.

    Raises:
        LookupError: The dataset has not been built, or carries no annotations.
    """
    path = network.archive_path.parent.parent / _NODES
    if not path.is_file():
        raise LookupError(f"{network.name!r} has no built {_NODES}; call cells.load() first.")

    with gzip.open(path, "rt", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, [])
        columns = [cell.strip() for cell in header[1:]]
        values: dict[str, dict[Any, Any]] = {column: {} for column in columns}
        for record in reader:
            if not record:
                continue
            node = int(record[0])
            for column, cell in zip(columns, record[1:], strict=False):
                if cell:
                    values[column][node] = cell

    if not any(values.values()):
        raise LookupError(f"{network.name!r} carries no per-cell annotations.")
    return NodeTable(values=values, origin=f"{SOURCE}/{network.name}")


def is_cached(
    name: str, *, k: int = DEFAULT_K, embedding: str | None = None, directed: bool = False
) -> bool:
    """Whether that network of *name* is already built, without fetching anything."""
    try:
        dataset = info(name)
    except KeyError:
        return False
    base = _dataset_dir(SOURCE, dataset.name)
    variant = base / _variant(embedding or dataset.embedding, k, directed)
    return (variant / _META).is_file() and (base / _NODES).is_file()
