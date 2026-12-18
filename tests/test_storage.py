"""Catalogue, local download and Drive export bookkeeping.

Regression tests for the three storage defects in the original notebook:
download_product returned two different types, export_to_drive merged metadata
backwards so the status never updated, and task ids were not columns.
"""

from __future__ import annotations

import sqlite3
import sys
import types

import pytest

from urban_monitoring.storage import (
    DriveExportManager,
    LocalDownloadManager,
    ProductCatalog,
    checksum,
    make_product_id,
)


@pytest.fixture
def catalog(project_root, config):
    return ProductCatalog(project_root, config)


# --------------------------------------------------------------------------- #
# Catalogue
# --------------------------------------------------------------------------- #
def test_catalog_creates_its_database(catalog):
    assert catalog.db_path.exists()
    with sqlite3.connect(catalog.db_path) as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(products)")}
    assert {"task_id", "drive_task_id", "schema_version"} <= columns


def test_register_and_get_round_trip(catalog):
    catalog.register("A_B_C_2023", {"theme": "lulc", "sensor": "landsat", "year": 2023,
                                    "bands": ["lulc"], "status": "DOWNLOADED"})
    record = catalog.get("A_B_C_2023")
    assert record["theme"] == "lulc"
    assert record["bands"] == ["lulc"]
    assert record["status"] == "DOWNLOADED"
    assert catalog.exists("A_B_C_2023")
    assert catalog.get("NOT_THERE") is None


def test_task_id_is_persisted_as_a_column(catalog):
    """Regression: task ids were dropped because they were not columns."""
    catalog.register("P_1", {"task_id": "TASK-1", "drive_task_id": "TASK-2"})
    record = catalog.get("P_1")
    assert record["task_id"] == "TASK-1"
    assert record["drive_task_id"] == "TASK-2"


def test_unknown_metadata_keys_survive_in_metadata_json(catalog):
    catalog.register("P_2", {"custom_field": "kept"})
    record = catalog.get("P_2")
    import json

    assert json.loads(record["metadata_json"])["custom_field"] == "kept"


def test_reregistering_preserves_created_at(catalog):
    catalog.register("P_3", {"status": "CREATED"})
    with sqlite3.connect(catalog.db_path) as conn:
        first = conn.execute(
            "SELECT created_at FROM products WHERE product_id='P_3'").fetchone()[0]
    catalog.register("P_3", {"status": "DOWNLOADED"})
    with sqlite3.connect(catalog.db_path) as conn:
        second = conn.execute(
            "SELECT created_at FROM products WHERE product_id='P_3'").fetchone()[0]
    assert first == second
    assert catalog.get("P_3")["status"] == "DOWNLOADED"


def test_update_changes_only_the_named_columns(catalog):
    catalog.register("P_4", {"theme": "lst", "status": "CREATED"})
    assert catalog.update("P_4", status="DOWNLOADED") is True
    record = catalog.get("P_4")
    assert record["status"] == "DOWNLOADED"
    assert record["theme"] == "lst"


def test_update_ignores_non_columns(catalog):
    catalog.register("P_5", {"theme": "lst"})
    assert catalog.update("P_5", not_a_column="x") is False


def test_list_filters(catalog):
    catalog.register("A", {"theme": "lulc", "year": 2020})
    catalog.register("B", {"theme": "lst", "year": 2020})
    catalog.register("C", {"theme": "lulc", "year": 2021})
    assert len(catalog.list()) == 3
    assert len(catalog.list(theme="lulc")) == 2
    assert len(catalog.list(year=2021)) == 1
    assert len(catalog.list(theme="lulc", year=2020)) == 1


def test_latest_end_date_tracks_the_update_cursor(catalog):
    assert catalog.latest_end_date("landsat") is None
    catalog.register("A", {"sensor": "landsat", "end_date": "2022-12-31"})
    catalog.register("B", {"sensor": "landsat", "end_date": "2023-12-31"})
    catalog.register("C", {"sensor": "sentinel2", "end_date": "2024-06-30"})
    assert catalog.latest_end_date("landsat") == "2023-12-31"
    assert catalog.latest_end_date("sentinel2") == "2024-06-30"


def test_counts_by_theme(catalog):
    catalog.register("A", {"theme": "lulc"})
    catalog.register("B", {"theme": "lulc"})
    catalog.register("C", {"theme": "uhi"})
    assert catalog.counts() == {"lulc": 2, "uhi": 1}


def test_migrates_a_catalog_from_the_original_schema(project_root, config):
    """A catalogue created by the old notebook lacks the new columns."""
    path = project_root / "metadata" / "catalog.sqlite"
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.execute("""
            CREATE TABLE products (
                product_id TEXT PRIMARY KEY, theme TEXT, product_type TEXT,
                sensor TEXT, mission TEXT, period TEXT, start_date TEXT,
                end_date TEXT, year INTEGER, gee_collection TEXT, local_path TEXT,
                drive_path TEXT, crs TEXT, resolution REAL, bands TEXT,
                band_combination TEXT, processing_date TEXT, status TEXT,
                checksum TEXT, quality TEXT, configuration_version TEXT,
                model_version TEXT, metadata_json TEXT, file_size_mb REAL)
        """)
        conn.execute("INSERT INTO products (product_id, theme) VALUES ('OLD', 'lulc')")

    catalog = ProductCatalog(project_root, config)
    with sqlite3.connect(path) as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(products)")}
    assert "task_id" in columns
    assert catalog.get("OLD")["theme"] == "lulc"


def test_checksum_changes_with_content(tmp_path):
    path = tmp_path / "x.bin"
    path.write_bytes(b"addis ababa")
    first = checksum(path)
    assert first == checksum(path)
    assert first.startswith("sha256:")
    path.write_bytes(b"addis ababA")
    assert checksum(path) != first


# --------------------------------------------------------------------------- #
# Local download return type
# --------------------------------------------------------------------------- #
def test_download_manager_paths(project_root, config, catalog):
    manager = LocalDownloadManager(project_root, config, catalog)
    target = manager.path_for("LULC_LANDSAT_2023", "lulc")
    assert target.parent.name == "lulc"
    assert target.name == "LULC_LANDSAT_2023.tif"

    satellite = manager.path_for("SAT_LANDSAT_2023", "satellite", sensor="landsat")
    assert satellite.parent.name == "landsat"


def test_download_returns_a_two_tuple_on_a_cache_hit(project_root, config, catalog, monkeypatch):
    """Regression: the cached branch returned a bare string, so unpacking raised."""
    manager = LocalDownloadManager(project_root, config, catalog)
    target = manager.path_for("CACHED", "lulc")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(b"raster")
    catalog.register("CACHED", {"status": "DOWNLOADED", "local_path": str(target)})

    result = manager.download("CACHED", image=None, theme="lulc")
    assert isinstance(result, tuple) and len(result) == 2
    path, task = result           # must not raise
    assert path == str(target)
    assert task is None


# --------------------------------------------------------------------------- #
# Drive export
# --------------------------------------------------------------------------- #
class _FakeTask:
    id = "FAKE-TASK-1"

    def start(self):
        self.started = True

    def status(self):
        return {"state": "READY"}


def _install_fake_ee(monkeypatch):
    fake = types.ModuleType("ee")
    fake.batch = types.SimpleNamespace(
        Export=types.SimpleNamespace(
            image=types.SimpleNamespace(toDrive=lambda **kwargs: _FakeTask())
        )
    )
    monkeypatch.setitem(sys.modules, "ee", fake)
    return fake


def test_drive_export_refused_when_disabled(project_root, config, catalog, monkeypatch):
    _install_fake_ee(monkeypatch)
    manager = DriveExportManager(project_root, config, catalog)
    assert manager.enabled is False
    assert manager.export("P", image=None) is None
    assert catalog.get("P") is None


def test_drive_export_records_the_new_status(project_root, config, catalog, monkeypatch):
    """Regression: metadata.update(existing) overwrote the new values."""
    _install_fake_ee(monkeypatch)
    config.set("storage.drive.enabled", True)
    catalog.register("P", {"theme": "lulc", "status": "EXPORT_PENDING",
                           "drive_path": "old/path"})

    manager = DriveExportManager(project_root, config, catalog, confirm=lambda _: True)
    task = manager.export("P", image=None, year=2023)

    assert isinstance(task, _FakeTask)
    record = catalog.get("P")
    assert record["status"] == "DRIVE_EXPORT_READY"
    assert record["drive_task_id"] == "FAKE-TASK-1"
    assert record["theme"] == "lulc"          # preserved from the old row
    assert record["year"] == 2023             # new value applied


def test_drive_export_cancellable(project_root, config, catalog, monkeypatch):
    _install_fake_ee(monkeypatch)
    config.set("storage.drive.enabled", True)
    catalog.register("P", {"drive_path": "old/path"})
    manager = DriveExportManager(project_root, config, catalog, confirm=lambda _: False)
    assert manager.export("P", image=None) is None


def test_product_id_helper():
    assert make_product_id("lulc", "landsat", "classification", 2023) == \
        "LULC_LANDSAT_CLASSIFICATION_2023"
