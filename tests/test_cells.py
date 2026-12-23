"""The curated single-cell source: the build script's kNN construction, catalog, loading."""

from __future__ import annotations

import gzip
import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import netgamut
from netgamut import cells
from netgamut.__main__ import main

STORE = "https://raw.githubusercontent.com/mapequation/netgamut-networks/main/single-cell/"

pytest.importorskip("scipy")


def _script() -> Any:
    """``scripts/build_cells_networks.py``, which builds the stored networks."""
    path = Path(__file__).resolve().parent.parent / "scripts" / "build_cells_networks.py"
    spec = importlib.util.spec_from_file_location("build_cells_networks", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_knn = _script()

# Twelve points in 3-D, and Scanpy 1.12's connectivities for them with
# sc.pp.neighbors(n_neighbors=5, transformer="sklearn"), upper triangle,
# rounded to six decimals.
POINTS = [
    [0.0, 0.3, -0.27], [-0.89, -0.45, -0.99], [0.06, 1.34, -0.49], [-0.62, 0.49, 0.36],
    [0.11, -0.93, -0.03], [0.7, -1.34, -0.46], [-1.9, -1.29, -1.84], [-0.24, -1.27, 0.27],
    [0.16, -0.19, -2.52], [-0.54, -0.05, 0.11], [-1.53, -0.48, -0.98], [-0.81, 1.06, -0.81],
]  # fmt: skip
SCANPY = [
    (0, 1, 0.429474), (0, 2, 0.873232), (0, 3, 0.874638), (0, 4, 0.29989), (0, 5, 0.341087),
    (0, 8, 0.445455), (0, 9, 1.0), (0, 11, 0.663149), (1, 4, 0.3831), (1, 6, 0.736408),
    (1, 7, 0.323575), (1, 8, 1.0), (1, 9, 0.636634), (1, 10, 1.0), (2, 3, 0.560589),
    (2, 9, 0.18752), (2, 11, 1.0), (3, 9, 1.0), (3, 11, 0.648169), (4, 5, 1.0), (4, 7, 1.0),
    (4, 9, 0.597341), (5, 7, 0.841569), (5, 9, 0.310085), (6, 8, 0.326752),
    (6, 9, 0.258765), (6, 10, 1.0), (7, 9, 0.479547), (8, 10, 0.448412), (8, 11, 0.428055),
    (9, 10, 0.415697), (9, 11, 0.322055), (10, 11, 0.350188),
]  # fmt: skip


# -- the construction -----------------------------------------------------
def test_connectivities_match_scanpy() -> None:
    indices, distances = _knn.nearest_neighbors(np.array(POINTS), 5)
    union = _knn.symmetrize(_knn.memberships(indices, distances)).tocoo()
    ours = {
        (int(i), int(j)): float(v)
        for i, j, v in zip(union.row, union.col, union.data, strict=True)
        if i < j
    }
    assert sorted(ours) == [(i, j) for i, j, _ in SCANPY]
    for i, j, expected in SCANPY:
        assert ours[(i, j)] == pytest.approx(expected, abs=2e-6)


def test_each_cell_lists_itself_first() -> None:
    indices, distances = _knn.nearest_neighbors(np.array(POINTS), 4)
    assert indices.shape == distances.shape == (12, 4)
    assert (indices[:, 0] == np.arange(12)).all()
    assert (distances[:, 0] == 0).all()
    assert (np.diff(distances, axis=1) >= 0).all()


def test_memberships_sum_to_log2_k() -> None:
    """UMAP's bandwidth is chosen so a cell's memberships sum to log2(k)."""
    rng = np.random.default_rng(1)
    points = rng.normal(size=(200, 8))
    k = 10
    matrix = _knn.memberships(*_knn.nearest_neighbors(points, k))
    sums = np.asarray(matrix.sum(axis=1)).ravel()
    assert sums == pytest.approx(np.log2(k), abs=1e-4)
    assert matrix.diagonal().sum() == 0
    assert matrix.max() == 1.0
    # Every cell's nearest neighbour gets exactly 1.
    assert (np.asarray(matrix.max(axis=1).todense()).ravel() == 1.0).all()


def test_union_is_symmetric_and_bounded() -> None:
    rng = np.random.default_rng(2)
    matrix = _knn.memberships(*_knn.nearest_neighbors(rng.normal(size=(100, 5)), 7))
    union = _knn.symmetrize(matrix)
    assert abs(union - union.T).max() == 0
    assert union.data.min() > 0
    assert union.data.max() <= 1.0


def test_duplicate_points_still_list_themselves_first() -> None:
    points = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
    indices, distances = _knn.nearest_neighbors(points, 3)
    assert (indices[:, 0] == np.arange(5)).all()
    assert all(len(set(row)) == 3 for row in indices.tolist())
    assert (distances[:, 0] == 0).all()


def test_k_out_of_range_is_refused() -> None:
    with pytest.raises(ValueError, match="k must be between 2"):
        _knn.nearest_neighbors(np.array(POINTS), 1)
    with pytest.raises(ValueError, match="k must be between 2"):
        _knn.nearest_neighbors(np.array(POINTS), 13)


# -- the catalog ----------------------------------------------------------
def test_catalog_entries_are_complete() -> None:
    assert len(cells.catalog()) >= 2
    for dataset in cells.datasets():
        assert dataset.source is not None and dataset.source.name.endswith(".h5ad")
        assert dataset.embedding.startswith("X_")
        for role in ("links", "links-directed", "nodes"):
            url = dataset.file(role).url
            assert url.startswith(STORE) and url.endswith(f"/{dataset.name}/{role}.csv.gz")
        assert dataset.columns, dataset.name
        assert dataset.nodes and dataset.edges
        assert dataset.edges_directed == dataset.nodes * (dataset.k - 1)
        assert dataset.domains == ("Biological",)
        assert dataset.directed is False
        assert dataset.citations and dataset.license
        assert dataset.node_metadata and dataset.node_attributes == dataset.columns


def test_info_search_and_describe() -> None:
    kidney = cells.info("Tabula-Sapiens-Kidney")
    assert kidney.name == "tabula-sapiens-kidney"
    assert kidney.embedding == "X_scvi"
    assert kidney.k == 15
    assert "cell_type" in kidney.columns
    assert cells.search("pbmc")[0].name == "pbmc68k-reduced"
    assert all(item.nodes <= 1000 for item in cells.search(max_nodes=1000))  # type: ignore[operator]
    text = cells.describe("tabula-sapiens-kidney")
    assert "X_scvi" in text and "cell_type" in text and "Tabula Sapiens" in text
    with pytest.raises(KeyError, match="Did you mean"):
        cells.info("tabula-sapiens-kidny")


def test_registered_with_the_cross_source_api() -> None:
    assert "cells" in netgamut.sources()
    found = netgamut.search(source="cells", domain="Biological")
    assert {match.name for match in found} == {item.name for item in cells.datasets()}
    match = next(match for match in found if match.name == "tabula-sapiens-kidney")
    assert match.weighted is True
    assert "cell_type" in (match.node_attributes or ())
    assert netgamut.search(node_attribute="broad_cell_class", source="cells")


def test_cli_lists_and_describes(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["list", "--source", "cells"]) == 0
    assert "tabula-sapiens-kidney" in capsys.readouterr().out
    assert main(["info", "pbmc68k-reduced", "--source", "cells"]) == 0
    assert "bulk_labels" in capsys.readouterr().out


# -- loading the stored files ----------------------------------------------
@pytest.fixture
def stored(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, int]:
    """Serve the kidney's three files from a tiny fake store; count the downloads."""
    files = {
        "links.csv.gz": "source,target,weight\n0,1,1\n0,2,0.5\n1,2,0.25\n",
        "links-directed.csv.gz": "source,target,weight\n0,1,1\n1,0,1\n2,0,0.5\n2,1,0.25\n",
        "nodes.csv.gz": (
            "node,obs_name,cell_type,free_annotation,broad_cell_class,compartment,"
            "cell_type_ontology_term_id,donor_id,assay,tissue\n"
            "0,AAAC-1,T cell,cd4 t,t cell,Immune,CL:0000084,TSP2,10x,kidney\n"
            "1,AAAG-1,T cell,cd8 t,t cell,Immune,CL:0000084,TSP2,10x,kidney\n"
            "2,AAAT-1,B cell,,b cell,Immune,CL:0000236,TSP2,10x,kidney\n"
        ),
    }
    calls = {"downloads": 0}

    def fake_download(url: str, target: Path, **_: Any) -> Path:
        if not target.exists():
            calls["downloads"] += 1
            target.write_bytes(gzip.compress(files[url.rsplit("/", 1)[-1]].encode()))
        return target

    monkeypatch.setattr(cells, "_download_file", fake_download)
    return calls


def test_load_reads_weighted_links(stored: dict[str, int]) -> None:
    net = cells.load("tabula-sapiens-kidney")
    assert net.source == "cells"
    assert net.dataset.directed is False
    assert net.weighted_links
    assert list(net.edges()) == [("0", "1"), ("0", "2"), ("1", "2")]
    assert stored["downloads"] == 1
    assert cells.is_cached("tabula-sapiens-kidney")
    assert not cells.is_cached("tabula-sapiens-kidney", directed=True)


def test_directed_is_its_own_file(stored: dict[str, int]) -> None:
    net = cells.load("tabula-sapiens-kidney", directed=True)
    assert net.dataset.directed is True
    assert net.dataset.edges == cells.info("tabula-sapiens-kidney").edges_directed
    assert ("1", "0") in set(net.edges())


def test_nodes_carry_the_annotations(stored: dict[str, int]) -> None:
    nodes = cells.load("tabula-sapiens-kidney").nodes()
    assert nodes.columns[:3] == ("obs_name", "cell_type", "free_annotation")
    assert nodes["cell_type"] == {0: "T cell", 1: "T cell", 2: "B cell"}
    assert nodes.partition("cell_type") == {0: 1, 1: 1, 2: 0}
    assert 2 not in nodes["free_annotation"]  # empty is missing, not a category
    assert nodes.labels() == {}  # barcodes are not node names
    cells.load("tabula-sapiens-kidney").nodes()
    assert stored["downloads"] == 2  # links and nodes, each once


def test_to_infomap_reads_the_weights(stored: dict[str, int]) -> None:
    pytest.importorskip("infomap")
    im = cells.load("tabula-sapiens-kidney").to_infomap(silent=True)
    im.run()
    assert im.num_nodes == 3
    assert im.num_links == 3
