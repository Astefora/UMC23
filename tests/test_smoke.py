"""End-to-end smoke test of the non-GEE path.

Exercises the same sequence the notebook runs -- init, configure, AOI,
validate, plan, then reports and figures from synthetic results -- so a break
anywhere in that chain shows up here rather than in front of a user with a live
Earth Engine session.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from urban_monitoring.aoi import AOIManager
from urban_monitoring.control import RunPlan
from urban_monitoring.lulc import LULCChangeDetector
from urban_monitoring.plotting import (
    class_area_bars,
    sensitivity_bars,
    time_series_grid,
    transition_heatmap,
    urban_expansion_bars,
)
from urban_monitoring.reporting import ReportGenerator
from urban_monitoring.storage import LocalDownloadManager, ProductCatalog, make_product_id
from urban_monitoring.time_series import TimeSeriesAnalyzer, analyse_series
from urban_monitoring.validation import SystemValidator


def test_end_to_end_without_gee(tmp_path, area_result, accuracy_result, expansion_result):
    root = tmp_path / "smoke"
    (root / "config").mkdir(parents=True)
    (root / "data").mkdir(parents=True)

    # 1. Configuration materialises its own defaults.
    from urban_monitoring.configuration import Configuration

    config = Configuration(root).load_all()
    config.set("aoi.path", "data/Addis_Ababa.shp")
    config.ensure_output_dirs()

    # 2. Study area.
    import geopandas as gpd
    from shapely.geometry import Polygon

    gdf = gpd.GeoDataFrame(
        {"name": ["aoi"]},
        geometry=[Polygon([(38.70, 8.95), (38.80, 8.95), (38.80, 9.05), (38.70, 9.05)])],
        crs="EPSG:4326",
    )
    gdf.to_file(root / "data" / "Addis_Ababa.shp")
    aoi = AOIManager(config.get("aoi.path"), config).load()
    summary = aoi.summarise()
    assert 100 < summary.area_km2 < 200
    assert summary.warnings == [], summary.warnings

    # 3. Validation.
    report = SystemValidator(config, project_root=root, aoi=aoi, require_gee=False).validate_all()
    assert report.ok, report.as_text()

    # 4. Run plan.
    plan = RunPlan.historical(1995, 2024)
    errors, warnings = plan.validate(config)
    assert errors == []
    coverage = {row["source"] for row in plan.coverage()}
    assert "Landsat 8 OLI/TIRS" in coverage

    # 5. Change detection arithmetic, straight from a synthetic matrix.
    detector = LULCChangeDetector.__new__(LULCChangeDetector)
    detector.config = config
    matrix = np.abs(np.random.default_rng(9).normal(30, 12, size=(6, 6)))
    np.fill_diagonal(matrix, np.abs(np.random.default_rng(10).normal(150, 40, size=6)))
    stats = detector.change_statistics(matrix)
    change = {
        "matrix": matrix,
        "table": pd.DataFrame(
            matrix,
            index=[f"{n} (2010)" for n in config.class_names],
            columns=[f"{n} (2023)" for n in config.class_names],
        ),
        "change_stats": stats,
        "year_t1": 2010,
        "year_t2": 2023,
        "scale": 30,
        "total_area_km2": float(matrix.sum()),
        "unaccounted_km2": 0.0,
    }
    rates = detector.annual_rates(stats, 2010, 2023)
    assert len(rates) == 6
    assert stats["gross_gain_km2"].sum() == pytest.approx(stats["gross_loss_km2"].sum())

    # 6. Trend analysis on a synthetic series.
    rng = np.random.default_rng(5)
    frame = pd.DataFrame(
        {"year": list(range(1995, 2024)), "band": "NDVI", "season": "dry", "label": "NDVI"}
    )
    frame["value"] = 0.55 - 0.002 * (frame["year"] - 1995) + rng.normal(0, 0.01, len(frame))
    trend = analyse_series(frame["year"], frame["value"], label="NDVI")
    assert trend["n"] == 29
    assert trend["theil_sen"]["slope"] < 0
    trends = TimeSeriesAnalyzer.__new__(TimeSeriesAnalyzer)
    trends.config = config
    table = trends.change_table({"NDVI": frame})
    assert table["significant"].iloc[0] is True or table["mk_trend"].iloc[0] == "decreasing"

    # 7. Reports.
    reports = ReportGenerator(root, config)
    lst = {
        "year": 2023, "mean": 27.4, "min": 18.1, "max": 39.2, "std": 3.1,
        "p5": 21.0, "p25": 25.0, "median": 27.0, "p75": 29.5, "p95": 33.0,
        "scale": 30, "problems": [],
    }
    uhi = {"method": "urban_rural_difference", "urban_mean_c": 29.8,
           "rural_mean_c": 25.1, "uhi_intensity_c": 4.7,
           "urban_class": 1, "rural_classes": [2, 3, 4]}
    hotspots = {"hotspot_km2": 42.0, "neutral_km2": 60.0, "coldspot_km2": 18.0,
                "total_km2": 120.0, "hotspot_percent": 35.0, "coldspot_percent": 15.0}
    pressure = {
        "active_indicators": ["lst", "ndbi", "ndvi_loss"],
        "dropped_indicators": ["no2"],
        "weight_total": 0.5,
        "normalisation": {},
        "mean": 48.2, "median": 46.0, "min": 4.0, "max": 96.0, "std": 14.0,
        "high_pressure_percent": 22.5,
        "class_table": pd.DataFrame(
            {"code": [1, 2, 3, 4], "class": ["Low", "Moderate", "High", "Very High"],
             "area_km2": [10.0, 60.0, 40.0, 10.0], "percent": [8.3, 50.0, 33.3, 8.3]}
        ),
        "total_area_km2": 120.0,
    }
    sensitivity = pd.DataFrame(
        {"scheme": ["configured", "equal"], "mean": [48.2, 44.0], "median": [46.0, 42.0],
         "std": [14.0, 13.0], "high_pressure_percent": [22.5, 19.0], "note": ["", ""]}
    )
    aq = [{
        "product": "NO2", "units": "mol/m^2", "mean": 4.1e-5, "median": 3.8e-5,
        "min": 1.0e-5, "max": 9.0e-5, "std": 1.2e-5, "p25": 3.0e-5, "p75": 5.0e-5,
        "p90": 6.5e-5, "native_scale_m": 1000,
        "description": "Tropospheric NO2 column number density",
        "caveat": "vertical column amount, not ground-level concentration",
    }]

    written = [
        reports.lulc_report(area_result, accuracy_result, 2023),
        reports.change_report(change),
        reports.urban_expansion_report(expansion_result),
        reports.lst_uhi_report(lst, uhi, hotspots, 2023),
        reports.air_quality_report(aq, "2018-2024"),
        reports.pressure_report(pressure, sensitivity),
        reports.integrated_report(
            {
                "lulc_change": change,
                "urban_expansion": expansion_result,
                "lst": lst,
                "uhi": uhi,
                "env_pressure": pressure,
                "accuracy": accuracy_result,
                "trends": table,
            }
        ),
    ]
    assert len(written) == 7
    for path in written:
        html = path.read_text(encoding="utf-8")
        assert html.startswith("<!DOCTYPE html>")
        assert "</html>" in html
        # The regression that started this: no unrendered f-string placeholders.
        import re

        assert not re.findall(r"\{[a-z_][a-z0-9_]*\}", html), path.name

    # 8. Figures.
    figures_dir = config.output_dir("figures")
    assert class_area_bars(area_result, figures_dir / "areas.png").exists()
    assert transition_heatmap(change, figures_dir / "transitions.png").exists()
    assert urban_expansion_bars(expansion_result, figures_dir / "expansion.png").exists()
    assert time_series_grid({"NDVI": frame}, figures_dir / "series.png").exists()
    assert sensitivity_bars(sensitivity, figures_dir / "sensitivity.png").exists()

    # 9. Catalogue bookkeeping.
    catalog = ProductCatalog(root, config)
    pid = make_product_id("lulc", "landsat", "classification", 2023)
    catalog.register(pid, {
        "theme": "lulc", "sensor": "landsat", "year": 2023,
        "start_date": "2023-01-01", "end_date": "2023-12-31",
        "status": "DOWNLOADED", "bands": ["lulc"],
    })
    assert catalog.exists(pid)
    assert catalog.latest_end_date("landsat") == "2023-12-31"
    downloads = LocalDownloadManager(root, config, catalog)
    assert downloads.path_for(pid, "lulc").parent.is_dir()

    # 10. Update plan sees the registered history.
    update = RunPlan.update(2024, 2025)
    errors, warnings = update.validate(config)
    assert errors == []
    assert not any("historical pass first" in w for w in warnings)
