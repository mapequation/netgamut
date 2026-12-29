"""Single-cell kNN networks from annotated atlases.

Single-cell analysis clusters cells on a network: each cell is linked to its
nearest neighbours in an embedding of its gene expression, and the modules
are read as cell types. This source holds such networks for annotated
datasets, with the experts' annotations as node metadata::

    from netgamut import cells

    net = cells.load("tabula-sapiens-kidney")   # 11,376 cells, 0.7 MB
    nodes = net.nodes()
    nodes["cell_type"]                # {0: 'kidney epithelial cell', ...}
    nodes.partition("cell_type")      # {0: 6, ...}, for AMI/NMI
    im = net.to_infomap(silent=True)

The networks are built once, from the AnnData file the authors published, by
``scripts/build_cells_networks.py`` in the netgamut repository, and stored in
mapequation/netgamut-networks; ``load`` downloads those files. The recipe is
Scanpy's ``sc.pp.neighbors``: ``k = 15`` nearest cells (the cell itself
counted) by Euclidean distance in the published embedding -- scVI for Tabula
Sapiens -- found exactly, and weighted with UMAP's fuzzy memberships,
symmetrised by fuzzy union. ``Dataset.source`` names the file it was built
from and ``Dataset.embedding`` the embedding.

``load(name, directed=True)`` returns the memberships before the union
instead, so a link runs from a cell to the ``k - 1`` cells it chose. Flow on
that network is not symmetric, which the undirected network averages away.

**Annotations are not ground truth for community structure.** A cell type is
an expert's call from marker genes, at a resolution the annotators chose, and
Tabula Sapiens ships three: ``cell_type`` (a Cell Ontology term),
``broad_cell_class`` and ``compartment``. Which one a partition agrees with
says as much about the level as about the method; see
:mod:`netgamut._core.nodes`.

Please cite the datasets you use; see ``Dataset.citations``.
"""

from __future__ import annotations

import csv
import gzip
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

from .._core.cache import cache_dir, cache_info, clear_cache, set_cache_dir
from .._core.cache import dataset_dir as _dataset_dir
from .._core.columns import Columns
from .._core.domains import DOMAINS
from .._core.download import DownloadError
from .._core.download import download as _download_file
from .._core.models import DataFile
from .._core.network import Network
from .._core.nodes import NodeTable
from ._catalog import Catalog, load_catalog, refresh
from ._models import Dataset

__all__ = [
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
_WEIGHTED = Columns(weight=2, names=("source", "target", "weight"), delimiter=",", header_row=True)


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

    Edge counts are those of the undirected network.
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
        lines.append(f"Links       {dataset.edges:,} undirected, k = {dataset.k}")
    if dataset.columns:
        lines.append(f"Annotations {', '.join(dataset.columns)}")
    if dataset.description:
        lines.append(f"Summary     {dataset.description[:400]}")
    lines.append(f"Page        {dataset.url}")
    if dataset.source is not None:
        lines.append(f"Built from  {dataset.source.url}")
        lines.append(f"            obsm[{dataset.embedding!r}]")
    if dataset.citations:
        lines.append("")
        lines.append("Source")
        for citation in dataset.citations:
            lines.append(f"  {citation[:200]}")
    if dataset.license:
        lines.append(f"License     {dataset.license}")
    return "\n".join(lines)


def _role(directed: bool) -> str:
    return "links-directed" if directed else "links"


def _target(dataset: Dataset, role: str) -> Path:
    return _dataset_dir(SOURCE, dataset.name) / Path(dataset.file(role).name).name


def load(
    name: str,
    *,
    directed: bool = False,
    force: bool = False,
    progress: Callable[[int, int | None], None] | bool | None = None,
    max_bytes: int | None = None,
) -> Network:
    """Download *name*'s links if not already cached, and return a handle to them.

    Args:
        name: Entry name, case-insensitive.
        directed: Each cell's links to its own ``k - 1`` neighbours, weighted
            by UMAP's memberships before they are symmetrised.
    """
    dataset = info(name)
    artifact = dataset.file(_role(directed))
    target = _target(dataset, _role(directed))
    _download_file(artifact.url, target, force=force, progress=progress, max_bytes=max_bytes)
    if directed:
        dataset = replace(dataset, directed=True, edges=dataset.edges_directed)
    return Network(
        dataset=dataset, file=artifact, archive_path=target, source=SOURCE, columns=_WEIGHTED
    )


def node_table(network: Network) -> NodeTable:
    """Read a dataset's per-cell annotations into the shared shape.

    Downloads ``nodes.csv.gz`` beside the links on first use. ``obs_name`` is
    the cell's id in the AnnData file, for joining back to the expression data.
    """
    dataset = info(network.dataset.name)
    target = _target(dataset, "nodes")
    _download_file(dataset.file("nodes").url, target)

    with gzip.open(target, "rt", newline="") as handle:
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
    return NodeTable(values=values, origin=f"{SOURCE}/{dataset.name}")


def is_cached(name: str, *, directed: bool = False) -> bool:
    """Whether *name*'s links are already downloaded, without fetching anything."""
    try:
        return _target(info(name), _role(directed)).is_file()
    except (KeyError, LookupError):
        return False
