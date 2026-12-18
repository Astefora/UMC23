"""Shared fixtures."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Make the package importable when running pytest from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from urban_monitoring.configuration import (  # noqa: E402
    DEFAULT_CLASSES,
    DEFAULT_MAIN,
    DEFAULT_SENSORS,
    DEFAULT_STORAGE,
    Configuration,
)


@pytest.fixture
def project_root(tmp_path: Path) -> Path:
    """A throwaway project directory."""
    root = tmp_path / "project"
    (root / "config").mkdir(parents=True)
    (root / "data" / "reference").mkdir(parents=True)
    return root


@pytest.fixture
def config(project_root: Path) -> Configuration:
    """Configuration with in-memory defaults, pointed at the temp root."""
    cfg = Configuration(project_root)
    cfg.documents = {
        "config.yaml": copy.deepcopy(DEFAULT_MAIN),
        "classes.yaml": copy.deepcopy(DEFAULT_CLASSES),
        "storage.yaml": copy.deepcopy(DEFAULT_STORAGE),
        "sensors.yaml": copy.deepcopy(DEFAULT_SENSORS),
    }
    cfg.loaded_from = {name: "in-memory-defaults" for name in cfg.FILES}
    cfg.validate()
    return cfg


@pytest.fixture
def aoi_file(project_root: Path) -> Path:
    """A small polygon inside the Addis Ababa expected window."""
    import geopandas as gpd
    from shapely.geometry import Polygon

    geometry = Polygon(
        [(38.70, 8.95), (38.80, 8.95), (38.80, 9.05), (38.70, 9.05), (38.70, 8.95)]
    )
    gdf = gpd.GeoDataFrame({"name": ["test_aoi"]}, geometry=[geometry], crs="EPSG:4326")
    path = project_root / "data" / "Addis_Ababa.shp"
    gdf.to_file(path)
    return path


@pytest.fixture
def area_result() -> dict:
    """A class-areas result shaped like LULCClassifier.class_areas returns."""
    table = pd.DataFrame(
        {
            "class": [1, 2, 3, 4, 5, 6],
            "name": ["Built-up", "Forest/Dense Vegetation", "Cropland", "Grassland",
                     "Bare Land", "Water"],
            "pixels": [3_000_000, 900_000, 1_400_000, 1_100_000, 500_000, 100_000],
            "area_km2": [270.0, 81.0, 126.0, 99.0, 45.0, 9.0],
        }
    )
    total = float(table["area_km2"].sum())
    table["percent"] = table["area_km2"] / total * 100.0
    return {
        "year": 2023,
        "table": table,
        "total_area_km2": total,
        "areas_km2": dict(zip(table["name"], table["area_km2"])),
        "percentages": dict(zip(table["name"], table["percent"])),
        "scale": 30,
        "pixel_counts": dict(zip(table["class"], table["pixels"])),
    }


@pytest.fixture
def accuracy_result(config) -> dict:
    """An accuracy result shaped like LULCClassifier.accuracy returns."""
    values = config.class_values
    names = config.class_names
    n = len(values)
    matrix = np.full((n, n), 8, dtype=int)
    np.fill_diagonal(matrix, 92)
    producers = matrix.diagonal() / matrix.sum(axis=1)
    consumers = matrix.diagonal() / matrix.sum(axis=0)
    per_class = pd.DataFrame(
        {
            "class": values,
            "name": names,
            "producers_accuracy": producers,
            "consumers_accuracy": consumers,
            "n_reference": matrix.sum(axis=1),
            "n_classified": matrix.sum(axis=0),
            "commission": 1.0 - consumers,
            "omission": 1.0 - producers,
        }
    )
    return {
        "overall_accuracy": float(matrix.diagonal().sum() / matrix.sum()),
        "kappa": 0.87,
        "n_samples": int(matrix.sum()),
        "confusion_matrix": matrix,
        "per_class": per_class,
        "reference_source": "worldcover:v200|validation",
    }


@pytest.fixture
def change_result(config) -> dict:
    """A change-detection result shaped like LULCChangeDetector.transition_matrix."""
    from urban_monitoring.lulc import LULCChangeDetector

    values = config.class_values
    n = len(values)
    rng = np.random.default_rng(4)
    matrix = np.abs(rng.normal(4.0, 2.0, size=(n, n)))
    np.fill_diagonal(matrix, np.abs(rng.normal(140.0, 30.0, size=n)))
    matrix[0, 2] += 18.0   # built-up gained from cropland
    matrix[2, 0] += 9.0    # cropland gained from built-up

    names = config.class_names
    table = pd.DataFrame(
        matrix,
        index=pd.Index([f"{x} (2010)" for x in names], name="from"),
        columns=pd.Index([f"{x} (2023)" for x in names], name="to"),
    )
    detector = LULCChangeDetector.__new__(LULCChangeDetector)
    detector.config = config
    return {
        "matrix": matrix,
        "table": table,
        "change_stats": detector.change_statistics(matrix),
        "year_t1": 2010,
        "year_t2": 2023,
        "scale": 30,
        "total_area_km2": float(matrix.sum()),
        "unaccounted_km2": 0.0,
    }


@pytest.fixture
def expansion_result() -> dict:
    return {
        "year_t1": 2010,
        "year_t2": 2023,
        "persistent_km2": 250.0,
        "new_km2": 74.0,
        "loss_km2": 6.0,
        "unchanged_km2": 300.0,
        "total_t1_km2": 256.0,
        "total_t2_km2": 324.0,
        "net_change_km2": 68.0,
        "expansion_rate_percent": 26.5625,
        "cagr_percent": 1.8354,
        "scale": 30,
    }
