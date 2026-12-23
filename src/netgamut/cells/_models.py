"""Metadata records for the curated single-cell source.

A single-cell dataset is not a network: it is a matrix of cells by genes, plus
the embeddings and annotations its authors computed. The network is built from
it once, by ``scripts/build_cells_networks.py``, and stored in
mapequation/netgamut-networks. A :class:`Dataset` records both ends: the
AnnData file it was built from (``source``, with the embedding and the
annotation columns used) and the stored files netgamut downloads (``files``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .._core.domains import domains_for_cells
from .._core.models import DataFile

__all__ = ["Dataset"]


@dataclass(frozen=True, slots=True)
class Dataset:
    """One curated single-cell dataset."""

    name: str
    title: str = ""
    description: str = ""
    #: The dataset's page, for humans.
    url: str = ""
    #: The AnnData file the network was built from, as its publisher serves it.
    source: DataFile | None = None
    #: The ``obsm`` embedding the kNN network was built in.
    embedding: str = ""
    #: Neighbours per cell, the cell itself included, as Scanpy counts ``n_neighbors``.
    k: int = 15
    #: The ``obs`` columns kept as node metadata, most specific annotation first.
    columns: tuple[str, ...] = ()
    #: The stored files, by role: ``links``, ``links-directed`` and ``nodes``.
    files: tuple[tuple[str, DataFile], ...] = ()
    #: Cells, which are the nodes.
    nodes: int | None = None
    #: Links in the undirected network.
    edges: int | None = None
    #: Links in the directed network: ``k - 1`` per cell.
    edges_directed: int | None = None
    #: The catalog lists the undirected network; ``load(directed=True)`` returns the other.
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

    def file(self, role: str) -> DataFile:
        """The stored file filling *role*.

        Raises:
            LookupError: This dataset stores no such file.
        """
        for current, item in self.files:
            if current == role:
                return item
        raise LookupError(f"{self.name!r} stores no {role!r} file.")

    # -- serialisation ---------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "title": self.title,
            "description": self.description,
            "url": self.url,
            "source": None if self.source is None else self.source.to_dict(),
            "embedding": self.embedding,
            "k": self.k,
            "columns": list(self.columns),
            "files": {role: item.to_dict() for role, item in self.files},
            "nodes": self.nodes,
            "edges": self.edges,
            "edges_directed": self.edges_directed,
            "citations": list(self.citations),
            "license": self.license,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Dataset:
        source = data.get("source")
        return cls(
            name=data["name"],
            title=data.get("title", ""),
            description=data.get("description", ""),
            url=data.get("url", ""),
            source=None if source is None else DataFile.from_dict(source),
            embedding=data.get("embedding", ""),
            k=data.get("k", 15),
            columns=tuple(data.get("columns", ())),
            files=tuple(
                (role, DataFile.from_dict(item)) for role, item in data.get("files", {}).items()
            ),
            nodes=data.get("nodes"),
            edges=data.get("edges"),
            edges_directed=data.get("edges_directed"),
            citations=tuple(data.get("citations", ())),
            license=data.get("license", ""),
        )
