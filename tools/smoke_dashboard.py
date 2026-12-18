"""Smoke test the Streamlit dashboard without active Earth Engine credentials.

Installs a resilient mock ``ee`` module, registers a synthetic study area,
and executes the real ``dashboard/app.py`` within Streamlit's official AppTest
testing harness.

The resulting test ensures that all tab widgets, layout views, pydeck maps, and
dataframes compile and render cleanly without code exceptions.

    python tools/smoke_dashboard.py
"""

from __future__ import annotations

import os
import sys
import tempfile
import types
from pathlib import Path

# Resolve project directories
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Color codes for clean CLI outputs
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
BOLD = "\033[1m"
RESET = "\033[0m"


# --------------------------------------------------------------------------- #
# Resilient Fake Earth Engine Mock Object Model
# --------------------------------------------------------------------------- #
class _FakeValue:
    """Chains any arbitrary attribute access, returning plausible getInfo() mock data."""

    def __init__(self, payload=None):
        self._payload = payload

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return _FakeValue(self._payload)

    def __call__(self, *args, **kwargs):
        return _FakeValue(self._payload)

    def __getitem__(self, key):
        return _FakeValue(self._payload)

    def __bool__(self):
        return True

    def getInfo(self):
        return self._payload


def _fake_image_collection(*_args, **_kwargs):
    return _FakeCollection()


class _FakeCollection:
    def size(self):
        return _FakeValue(142)

    def filterDate(self, *a, **k):
        return self

    def filterBounds(self, *a, **k):
        return self

    def filter(self, *a, **k):
        return self

    def map(self, *a, **k):
        return self

    def merge(self, other):
        return self

    def distinct(self, *a, **k):
        return self

    def select(self, *a, **k):
        return self

    def reduce(self, *a, **k):
        return _FakeImage()

    def mean(self):
        return _FakeImage()

    def median(self):
        return _FakeImage()

    def first(self):
        return _FakeImage()

    def sort(self, *a, **k):
        return self

    def limit(self, *a, **k):
        return self

    def reduceColumns(self, *a, **k):
        return _FakeValue({"groups": [{"group": "2023-01", "mean": 4.0e-5}]})

    def set(self, *a, **k):
        return self

    def bandNames(self, *a, **k):
        return _FakeValue(["value"])

    def setProps(self, *a, **k):
        return self

    def aggregate_histogram(self, *a, **k):
        return _FakeValue({"1": 100, "2": 100, "3": 100, "4": 100, "5": 100, "6": 100})

    def randomColumn(self, *a, **k):
        return self

    def toList(self, *a, **k):
        return _FakeValue([])


class _FakeImage:
    BANDS = [
        "blue", "green", "red", "nir", "swir1", "swir2", "thermal",
        "NDVI", "EVI", "SAVI", "NDWI", "MNDWI", "NDBI", "NDMI", "BSI",
        "elevation", "slope", "aspect_sin", "aspect_cos", "UHI", "hotspots"
    ]

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return self

    def bandNames(self):
        return _FakeValue(list(self.BANDS))

    def select(self, *a, **k):
        return self

    def rename(self, *a, **k):
        return self

    def addBands(self, *a, **k):
        return self

    def clip(self, *a, **k):
        return self

    def reproject(self, *a, **k):
        return self

    def resample(self, *a, **k):
        return self

    def reduceNeighborhood(self, *a, **k):
        return self

    def toFloat(self, *a, **k):
        return self

    def toInt(self, *a, **k):
        return self

    def updateMask(self, *a, **k):
        return self

    def projection(self, *a, **k):
        return _FakeValue("EPSG:4326")

    def mask(self, *a, **k):
        return self

    def getDownloadURL(self, *a, **k):
        return "https://earthengine.googleapis.com/v1/projects/fake/downloads"

    def reduceRegion(self, *a, **k):
        return _FakeValue({
            "LST_mean": 27.4, "LST_min": 18.1, "LST_max": 39.2, "LST_stdDev": 3.1,
            "LST_p5": 21.0, "LST_p25": 25.0, "LST_p50": 27.0, "LST_p75": 29.5,
            "LST_p95": 33.0, "LST_p75": 29.5,
            "UHI_p90": 4.2,
            "UHI_mean": 2.1, "UHI_stdDev": 0.8,
            "environmental_pressure_mean": 48.2, "environmental_pressure_min": 4.0,
            "environmental_pressure_max": 96.0, "environmental_pressure_stdDev": 14.0,
            "environmental_pressure_p50": 46.0,
            "value_p2": 0.0, "value_p98": 1.0,
            "NDBI_p2": -0.4, "NDBI_p98": 0.4, "NDVI_p2": 0.1, "NDVI_p98": 0.8,
            "lulc": {"1": 500, "2": 1500, "3": 1200, "4": 800, "5": 100, "6": 50},
            "hotspots": {"-1": 500, "0": 3000, "1": 400, "2": 100}
        })

    def getThumbURL(self, params=None):
        # A valid 1x1 transparent PNG, so pydeck BitmapLayer receives an executable URL
        return ("data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJ"
                "AAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")

    def getInfo(self):
        return {"bands": [{"id": b} for b in self.BANDS]}


def _install_fake_ee() -> None:
    """Mock the Google Earth Engine module inside sys.modules."""
    ee = types.ModuleType("ee")

    ee.Initialize = lambda *a, **k: None
    ee.Authenticate = lambda *a, **k: None
    ee.ImageCollection = _fake_image_collection
    ee.serializer = types.SimpleNamespace(
        encode=lambda obj, for_cloud_api=False: {}
    )

    class _FakeImageClass:
        def __new__(cls, *args, **kwargs):
            return _FakeImage()

        @staticmethod
        def constant(value=0):
            return _FakeImage()

        @staticmethod
        def pixelArea():
            return _FakeImage()

        @staticmethod
        def unitScale(*a, **k):
            return _FakeImage()

        @staticmethod
        def load(*a, **k):
            return _FakeImage()

    ee.Image = _FakeImageClass
    ee.Geometry = lambda *a, **k: _FakeValue()
    ee.FeatureCollection = lambda *a, **k: _FakeValue()
    ee.Feature = lambda *a, **k: _FakeValue()
    ee.Date = lambda *a, **k: _FakeValue("2023-06-01")
    ee.Number = lambda *a, **k: _FakeValue(0)
    ee.Filter = types.SimpleNamespace(
        lt=lambda *a, **k: _FakeValue(), gt=lambda *a, **k: _FakeValue(),
        eq=lambda *a, **k: _FakeValue(), gte=lambda *a, **k: _FakeValue(),
        calendarRange=lambda *a, **k: _FakeValue(),
    )
    ee.Reducer = types.SimpleNamespace(
        mean=lambda: _FakeValue(), median=lambda: _FakeValue(), min=lambda: _FakeValue(),
        max=lambda: _FakeValue(), mode=lambda: _FakeValue(), stdDev=lambda: _FakeValue(),
        sum=lambda: _FakeValue(), percentile=lambda *a, **k: _FakeValue(),
        frequencyHistogram=lambda: _FakeValue(),
    )
    ee.Terrain = types.SimpleNamespace(slope=lambda d: _FakeImage(), aspect=lambda d: _FakeImage())
    ee.Classifier = types.SimpleNamespace(smileRandomForest=lambda n: _FakeValue())
    ee.Kernel = types.SimpleNamespace(circle=lambda **k: _FakeValue())
    ee.batch = types.SimpleNamespace(Export=types.SimpleNamespace(image=types.SimpleNamespace()))

    sys.modules["ee"] = ee


def _synthetic_aoi(root: Path) -> None:
    """Write a valid vector shapefile to stub the project's study area boundary."""
    import geopandas as gpd
    from shapely.geometry import Polygon

    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    gdf = gpd.GeoDataFrame(
        {"name": ["smoke_aoi"]},
        geometry=[Polygon([(38.70, 8.95), (38.80, 8.95), (38.80, 9.05), (38.70, 9.05), (38.70, 8.95)])],
        crs="EPSG:4326",
    )
    gdf.to_file(data_dir / "Addis_Ababa.shp")


def _generate_synthetic_configs(root: Path) -> None:
    """Write functional mock configuration files to support execution."""
    config_dir = root / "config"
    config_dir.mkdir(parents=True, exist_ok=True)

    # config.yaml (including metadata paths and worldcover mappings)
    config_content = """
project:
  name: GEE Smoke Test
  version: 2.0.0
gee:
  project: fake-project-id
aoi:
  path: data/Addis_Ababa.shp
  crs: EPSG:4326
processing:
  cloud_threshold: 20
  scale: 30
  max_pixels: 1000000000
analysis:
  min_samples_per_class: 100
  validation_split: 0.3
  rf_trees: 150
  reference_source: worldcover
  worldcover:
    class_map:
      50: 1
      10: 2
      40: 3
      30: 4
      20: 4
      60: 5
      80: 6
environmental_pressure:
  weights:
    lst: 0.25
    uhi: 0.25
    ndbi: 0.25
    ndvi: 0.25
storage:
  catalog:
    path: metadata/catalog.sqlite
  local:
    base_path: outputs
"""
    (config_dir / "config.yaml").write_text(config_content, encoding="utf-8")

    # classes.yaml
    classes_content = """
lulc_classes:
  1:
    name: Built-up
    color: '#FF0000'
    urban: true
  2:
    name: Forest/Dense Vegetation
    color: '#006400'
    urban: false
  3:
    name: Cropland
    color: '#FFFF00'
    urban: false
  4:
    name: Grassland
    color: '#90EE90'
    urban: false
  5:
    name: Bare Land
    color: '#D2B48C'
    urban: false
  6:
    name: Water
    color: '#0000FF'
    urban: false
"""
    (config_dir / "classes.yaml").write_text(classes_content, encoding="utf-8")


def main() -> int:
    from streamlit.testing.v1 import AppTest

    # Install Fake EE Mock Layer
    _install_fake_ee()

    # Build Isolated Throwaway Sandbox Workspace
    workspace = Path(tempfile.mkdtemp(prefix="dash_smoke_"))
    _generate_synthetic_configs(workspace)
    _synthetic_aoi(workspace)

    # Route project root environments
    os.environ["URBAN_PROJECT_ROOT"] = str(workspace)

    # ----------------------------------------------------------------------- #
    # Inject Mock Module Functions for Python testing namespaces
    # ----------------------------------------------------------------------- #
    from urban_monitoring import lulc

    def fake_accuracy(self, classified, validation, scale=None):
        import pandas as pd
        return {
            "overall_accuracy": 0.887,
            "kappa": 0.864,
            "n_samples": 600,
            "confusion_matrix": None,
            "per_class": pd.DataFrame({
                "class": self.config.class_values,
                "name": self.config.class_names,
                "producers_accuracy": [0.9] * 6,
                "consumers_accuracy": [0.88] * 6,
                "n_reference": [100] * 6,
                "n_classified": [102] * 6,
                "commission": [0.12] * 6,
                "omission": [0.10] * 6,
            }),
            "reference_source": "smoke-test:stub",
        }

    lulc.LULCClassifier.accuracy = fake_accuracy

    def fake_build(aoi, config):
        return lulc.ReferenceData(_FakeValue(), config, source="smoke-test:stub", year=2021)

    lulc.ReferenceData.build = staticmethod(fake_build)
    lulc.ReferenceData.check_balance = lambda self: []
    lulc.ReferenceData.split = lambda self, fraction=None, seed=11: (self, self)

    # ----------------------------------------------------------------------- #
    # Execute AppTest Harness
    # ----------------------------------------------------------------------- #
    print(f"{BOLD}Initializing Streamlit test harness...{RESET}")
    at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=120)
    
    # Run the dashboard targeting our dummy workspace
    at.run()
    at.text_input[0].set_value(str(workspace)).run()

    # Clean styling and test regressions checking
    source_problems = []
    app_source = (ROOT / "dashboard" / "app.py").read_text()
    
    # Catch Streamlit 2026 legacy attribute regressions
    deprecated = app_source.count("use_container_width")
    if deprecated:
        source_problems.append(f"use_container_width found ({deprecated} instance(s)). Use width='stretch' instead.")

    # ----------------------------------------------------------------------- #
    # Compile & Print Detailed Smoke Test Report
    # ----------------------------------------------------------------------- #
    print("\n" + "=" * 78)
    print(f"{BOLD}            DASHBOARD SMOKE TEST REPORT{RESET}")
    print("=" * 78)
    print(f"Temporary Workspace  : {workspace}")
    print(f"Tabs Rendered Successfully : {len(at.tabs)}")
    print(f"Metric Widgets Renders    : {len(at.metric)}")
    print(f"Dataframe Tables Renders  : {len(at.dataframe)}")
    print(f"Line & Bar Chart Renders  : {len(at.get('line_chart')) + len(at.get('bar_chart'))}")
    
    # Evaluate errors
    exceptions = [e.value for e in at.exception]
    errors = [err.value for e in at.error]
    warnings = [w.value for w in at.warning]
    
    print("-" * 78)
    if exceptions:
        print(f"{RED}Exceptions Raised ({len(exceptions)}):{RESET}")
        for exc in exceptions:
            print(f"  • {exc}")
    else:
        print(f"Exceptions Raised         : {GREEN}None{RESET}")

    if source_problems:
        print(f"{YELLOW}Source Warnings ({len(source_problems)}):{RESET}")
        for prob in source_problems:
            print(f"  • {prob}")
    else:
        print(f"Syntax & Style Regressions: {GREEN}Passed{RESET}")

    if warnings:
        print(f"{YELLOW}Runtime Warnings ({len(warnings)}):{RESET}")
        for wrn in warnings:
            print(f"  • {wrn}")
    else:
        print(f"Runtime Warnings          : {GREEN}None{RESET}")
    print("=" * 78)

    # Determine final outcome code
    failed = bool(exceptions) or bool(source_problems)
    if failed:
        print(f"{RED}{BOLD}STATUS: FAIL — Fix highlighted errors before pushing to production.{RESET}\n")
        return 1
    else:
        print(f"{GREEN}{BOLD}STATUS: SUCCESS — Dashboard compiles and renders perfectly!{RESET}\n")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())