"""The curated single-cell source: kNN construction, catalog, build and registration."""

from __future__ import annotations

import gzip
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import netgamut
from netgamut import cells
from netgamut.__main__ import main

pytest.importorskip("scipy")
from netgamut.cells import _knn  # noqa: E402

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
        assert dataset.primary_file is not None
        assert dataset.primary_file.url.startswith("https://")
        assert dataset.primary_file.name.endswith(".h5ad")
        assert dataset.embedding in dataset.embeddings
        assert dataset.columns, dataset.name
        assert dataset.nodes and dataset.edges
        assert dataset.domains == ("Biological",)
        assert dataset.directed is False
        assert dataset.citations and dataset.license
        assert dataset.node_metadata and dataset.node_attributes == dataset.columns


def test_info_search_and_describe() -> None:
    kidney = cells.info("Tabula-Sapiens-Kidney")
    assert kidney.name == "tabula-sapiens-kidney"
    assert kidney.embedding == "X_scvi"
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


# -- building from an .h5ad -----------------------------------------------
@pytest.fixture
def toy_h5ad(tmp_path: Path) -> Path:
    """A small AnnData file shaped like a Tabula Sapiens download."""
    anndata = pytest.importorskip("anndata")
    import pandas as pd

    rng = np.random.default_rng(3)
    n = 60
    groups = np.repeat(["T cell", "B cell", "monocyte"], n // 3)
    centres = {"T cell": 0.0, "B cell": 6.0, "monocyte": 12.0}
    scvi = np.stack([rng.normal(loc=centres[group], size=4) for group in groups])
    obs = pd.DataFrame(
        {
            "cell_type": pd.Categorical(groups),
            "compartment": pd.Categorical(
                ["lymphoid" if group != "monocyte" else "myeloid" for group in groups]
            ),
            "donor_id": pd.Categorical(["TSP1"] * n),
            "unused": np.arange(n),
        },
        index=[f"cell{i}" for i in range(n)],
    )
    adata = anndata.AnnData(X=np.zeros((n, 2), dtype=np.float32), obs=obs)
    adata.obsm["X_scvi"] = scvi.astype(np.float32)
    adata.obsm["X_pca"] = scvi[:, :3].astype(np.float32)
    path = tmp_path / "toy.h5ad"
    adata.write_h5ad(path)
    return path


@pytest.fixture
def toy_dataset(toy_h5ad: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Point the catalog at one entry whose download copies *toy_h5ad*."""
    entry = cells.Dataset(
        name="toy-atlas",
        description="toy",
        files=(cells.DataFile("toy.h5ad", "https://example.org/toy.h5ad"),),
        url="https://example.org",
        embedding="X_scvi",
        embeddings=("X_pca", "X_scvi"),
        columns=("cell_type", "compartment", "donor_id"),
        nodes=60,
        citations=("Toy.",),
        license="CC0",
    )
    monkeypatch.setattr(cells._catalog, "_cached", cells.Catalog(datasets=(entry,)))
    calls = {"downloads": 0}

    def fake_download(url: str, target: Path, **_: Any) -> Path:
        if not target.exists():
            calls["downloads"] += 1
            shutil.copy(toy_h5ad, target)
        return target

    monkeypatch.setattr(cells, "_download_file", fake_download)
    return calls


def _rows(path: Path) -> list[list[str]]:
    with gzip.open(path, "rt") as handle:
        return [line.rstrip("\n").split(",") for line in handle]


def test_load_builds_the_undirected_graph(toy_dataset: dict[str, int]) -> None:
    net = cells.load("toy-atlas")
    assert net.source == "cells"
    assert net.dataset.directed is False
    assert net.weighted_links
    rows = _rows(net.archive_path)
    assert all(int(source) < int(target) for source, target, _ in rows)
    assert net.dataset.edges == len(rows)
    assert all(0 < float(weight) <= 1 for _, _, weight in rows)

    # Same graph as building it by hand from the embedding.
    import anndata

    points = np.asarray(anndata.read_h5ad(cells._artifact(net.dataset)[1]).obsm["X_scvi"])
    union = _knn.symmetrize(_knn.memberships(*_knn.nearest_neighbors(points, 15)))
    assert len(rows) == (union.nnz // 2)

    # The three groups are far apart, so no link crosses between them.
    nodes = net.nodes()
    cell_type = nodes["cell_type"]
    assert all(cell_type[int(s)] == cell_type[int(t)] for s, t, _ in rows)


def test_nodes_carry_the_catalogued_annotations(toy_dataset: dict[str, int]) -> None:
    nodes = cells.load("toy-atlas").nodes()
    assert nodes.columns == ("obs_name", "cell_type", "compartment", "donor_id")
    assert nodes["obs_name"][0] == "cell0"
    assert nodes.categories("cell_type") == ("B cell", "T cell", "monocyte")
    assert len(set(nodes.partition("compartment").values())) == 2
    assert "unused" not in nodes
    assert nodes.labels() == {}  # barcodes are not node names


def test_variants_are_cached_separately(toy_dataset: dict[str, int]) -> None:
    default = cells.load("toy-atlas")
    wider = cells.load("toy-atlas", k=30)
    pca = cells.load("toy-atlas", embedding="X_pca")
    directed = cells.load("toy-atlas", directed=True)
    paths = {default.archive_path, wider.archive_path, pca.archive_path, directed.archive_path}
    assert len(paths) == 4
    assert toy_dataset["downloads"] == 1
    assert wider.dataset.edges > default.dataset.edges  # type: ignore[operator]
    assert cells.is_cached("toy-atlas", k=30)
    assert not cells.is_cached("toy-atlas", k=20)

    assert directed.dataset.directed is True
    rows = _rows(directed.archive_path)
    out_degree: dict[str, int] = {}
    for source, _, _ in rows:
        out_degree[source] = out_degree.get(source, 0) + 1
    assert set(out_degree.values()) == {14}  # k - 1 neighbours each
    assert directed.dataset.edges == 60 * 14


def test_second_load_reads_the_cache(
    toy_dataset: dict[str, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    first = cells.load("toy-atlas")

    def refuse(*_: Any, **__: Any) -> None:
        raise AssertionError("built twice")

    monkeypatch.setattr(cells, "_materialise", refuse)
    again = cells.load("toy-atlas")
    assert again.archive_path == first.archive_path
    assert again.dataset.edges == first.dataset.edges


def test_keep_h5ad_false_removes_the_download(toy_dataset: dict[str, int]) -> None:
    net = cells.load("toy-atlas", keep_h5ad=False)
    assert not cells._artifact(net.dataset)[1].exists()
    assert net.archive_path.is_file()
    assert net.nodes().columns  # annotations survive without the file


def test_unknown_embedding_is_refused(toy_dataset: dict[str, int]) -> None:
    with pytest.raises(KeyError, match="no embedding 'X_umap'"):
        cells.load("toy-atlas", embedding="X_umap")


def test_to_infomap_reads_the_weights(toy_dataset: dict[str, int]) -> None:
    pytest.importorskip("infomap")
    net = cells.load("toy-atlas")
    im = net.to_infomap(silent=True, two_level=True, num_trials=2, seed=1)
    result = im.run()
    assert im.num_nodes == 60
    assert result.num_top_modules == 3
