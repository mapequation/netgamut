"""Metadata records for the curated single-cell source.

A single-cell dataset is not a network: it is a matrix of cells by genes, plus
the embeddings and annotations its authors computed. The network is a
construction on top -- each cell linked to its nearest neighbours in an
embedding -- so a :class:`Dataset` here records which embedding the
construction starts from and which per-cell annotations to carry over as
node metadata, next to the usual download and citation fields.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .._core.domains import domains_for_cells
from .._core.models import DataFile

__all__ = ["DEFAULT_K", "Dataset"]

#: Neighbours per cell, the cell itself included: Scanpy's ``n_neighbors`` default.
DEFAULT_K = 15


@dataclass(frozen=True, slots=True)
class Dataset:
    """One curated single-cell dataset."""

    name: str
    title: str = ""
    description: str = ""
    #: The ``.h5ad`` AnnData file, as its publisher serves it.
    files: tuple[DataFile, ...] = ()
    #: The dataset's page, for humans.
    url: str = ""
    #: The ``obsm`` key the kNN graph is built from unless another is asked for.
    embedding: str = ""
    #: Every ``obsm`` key in the file that is a usable embedding (not a 2-D plot layout).
    embeddings: tuple[str, ...] = ()
    #: The ``obs`` columns carried over as node metadata, most specific annotation first.
    columns: tuple[str, ...] = ()
    #: Cells in the file: the network's nodes.
    nodes: int | None = None
    #: Links in the default network (``k = 15``, undirected), as measured when the
    #: entry was added. Other choices of ``k`` give other counts.
    edges: int | None = None
    #: The default network is the symmetrised kNN graph; :func:`~netgamut.cells.load`
    #: with ``directed=True`` returns each cell's own neighbour list instead.
    directed: bool = False
    citations: tuple[str, ...] = ()
    license: str = ""

    # -- shared interface -------------------------------------------------
    @property
    def domains(self) -> tuple[str, ...]:
        """Normalised domains, shared with every other source."""
        return domains_for_cells(self.name)

    @property
    def weighted(self) -> bool:
        """Links carry UMAP's fuzzy membership weights."""
        return True

    @property
    def node_attributes(self) -> tuple[str, ...]:
        """The annotation columns :meth:`~netgamut.Network.nodes` returns."""
        return self.columns

    @property
    def node_metadata(self) -> bool:
        return bool(self.columns)

    @property
    def primary_file(self) -> DataFile | None:
        return self.files[0] if self.files else None

    # -- serialisation ---------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "title": self.title,
            "description": self.description,
            "files": [item.to_dict() for item in self.files],
            "url": self.url,
            "embedding": self.embedding,
            "embeddings": list(self.embeddings),
            "columns": list(self.columns),
            "nodes": self.nodes,
            "edges": self.edges,
            "citations": list(self.citations),
            "license": self.license,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Dataset:
        return cls(
            name=data["name"],
            title=data.get("title", ""),
            description=data.get("description", ""),
            files=tuple(DataFile.from_dict(item) for item in data.get("files", [])),
            url=data.get("url", ""),
            embedding=data.get("embedding", ""),
            embeddings=tuple(data.get("embeddings", ())),
            columns=tuple(data.get("columns", ())),
            nodes=data.get("nodes"),
            edges=data.get("edges"),
            citations=tuple(data.get("citations", ())),
            license=data.get("license", ""),
        )
