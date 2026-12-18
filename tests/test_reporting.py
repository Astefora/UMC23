"""Report rendering.

The regression that matters: the change report's Methodology block was a plain
string inside an f-string method, so the published HTML contained the literal
text "{year_t1}".  Every report test scans its output for leftover braces.
"""

from __future__ import annotations

import re

import pandas as pd
import pytest

from urban_monitoring.reporting import ReportGenerator, df_html, fmt, fmt_e


@pytest.fixture
def generator(project_root, config):
    return ReportGenerator(project_root, config)


def assert_clean(html: str, label: str):
    """No unrendered f-string placeholders may reach the published HTML."""
    leftovers = re.findall(r"\{[a-z_][a-z0-9_]*\}", html)
    assert not leftovers, f"{label} contains unrendered placeholders: {leftovers}"
    assert "NoneType" not in html
    assert "nan" not in html.replace("nan'", "")  # pandas na_rep handles this


def test_fmt_handles_missing_values():
    assert fmt(None) == "n/a"
    assert fmt(float("nan")) == "n/a"
    assert fmt(float("inf")) == "n/a"
    assert fmt(1234.5678, 2) == "1,234.57"
    assert fmt(12.5, 1, "%") == "12.5%"
    assert fmt("text") == "text"
    assert fmt_e(None) == "n/a"
    assert fmt_e(1.23456e-5, 3) == "1.235e-05"


def test_df_html_handles_empty_and_none():
    assert "No data available" in df_html(None)
    assert "No data available" in df_html(pd.DataFrame())


def test_lulc_report(generator, area_result, accuracy_result):
    path = generator.lulc_report(area_result, accuracy_result, year=2023)
    html = path.read_text(encoding="utf-8")
    assert_clean(html, "lulc report")
    assert "Built-up" in html
    assert "Kappa" in html
    assert "worldcover" in html
    assert "<!DOCTYPE html>" in html
    # No external assets: the report must stand alone.
    assert "http://" not in html and "https://" not in html.replace('lang="en"', "")


def test_lulc_report_without_accuracy_warns(generator, area_result):
    path = generator.lulc_report(area_result, None, year=2023)
    html = path.read_text(encoding="utf-8")
    assert_clean(html, "lulc report (no accuracy)")
    assert "No accuracy assessment available" in html


def test_lulc_report_flags_a_poor_kappa(generator, area_result, accuracy_result):
    accuracy_result["kappa"] = 0.21
    path = generator.lulc_report(area_result, accuracy_result, year=2023)
    html = path.read_text(encoding="utf-8")
    assert "Kappa below 0.4" in html


def test_change_report_renders_the_actual_years(generator, change_result):
    """Regression: the published HTML said 'imagery from {year_t1}'."""
    path = generator.change_report(change_result)
    html = path.read_text(encoding="utf-8")
    assert_clean(html, "change report")
    assert "imagery from 2010 and 2023" in html
    assert "{year_t1}" not in html
    assert "Forest/Dense Vegetation" in html


def test_urban_expansion_report(generator, expansion_result):
    path = generator.urban_expansion_report(expansion_result)
    html = path.read_text(encoding="utf-8")
    assert_clean(html, "urban expansion report")
    assert "New built-up" in html
    assert "1.84%/yr" in html or "1.84" in html


def test_lst_uhi_report(generator):
    lst = {
        "year": 2023, "mean": 27.4, "min": 18.1, "max": 39.2, "std": 3.1,
        "p5": 21.0, "p25": 25.0, "median": 27.0, "p75": 29.5, "p95": 33.0,
        "scale": 30, "problems": [],
    }
    uhi = {"method": "urban_rural_difference", "urban_mean_c": 29.8,
           "rural_mean_c": 25.1, "uhi_intensity_c": 4.7,
           "urban_class": 1, "rural_classes": [2, 3, 4]}
    hotspots = {"hotspot_km2": 42.0, "neutral_km2": 560.0, "coldspot_km2": 18.0,
                "total_km2": 620.0, "hotspot_percent": 6.8, "coldspot_percent": 2.9}

    path = generator.lst_uhi_report(lst, uhi, hotspots, year=2023)
    html = path.read_text(encoding="utf-8")
    assert_clean(html, "lst/uhi report")
    assert "UHI intensity" in html
    # The report must not call a local z-score Getis-Ord.
    assert "not by Getis-Ord" in html


def test_lst_uhi_report_surfaces_qc_problems(generator):
    lst = {
        "year": 2023, "mean": -98.0, "min": -120.0, "max": 40.0, "std": 30.0,
        "p5": -100.0, "p25": -99.0, "median": -98.0, "p75": 20.0, "p95": 35.0,
        "scale": 30, "problems": ["mean LST -98.00 C is outside the plausible range"],
    }
    path = generator.lst_uhi_report(lst, None, None, year=2023)
    html = path.read_text(encoding="utf-8")
    assert "Quality control problems" in html


def test_lst_uhi_report_handles_missing_statistics(generator):
    lst = {"year": 2023, "mean": None, "min": None, "max": None, "std": None,
           "p5": None, "p25": None, "median": None, "p75": None, "p95": None,
           "scale": 30, "problems": ["LST reduction returned no valid pixels"]}
    path = generator.lst_uhi_report(lst, None, None, year=2023)
    assert_clean(path.read_text(encoding="utf-8"), "lst report with no data")


def test_air_quality_report(generator):
    stats = [
        {
            "product": "NO2", "units": "mol/m^2", "mean": 4.1e-5, "median": 3.8e-5,
            "min": 1.0e-5, "max": 9.0e-5, "std": 1.2e-5, "p25": 3.0e-5,
            "p75": 5.0e-5, "p90": 6.5e-5, "native_scale_m": 1000,
            "description": "Tropospheric NO2 column number density",
            "caveat": "vertical column amount, not ground-level concentration",
        }
    ]
    series = {"NO2": pd.DataFrame({"month": ["2023-01", "2023-02"],
                                   "mean": [4.0e-5, 4.2e-5], "product": ["NO2"] * 2,
                                   "units": ["mol/m^2"] * 2})}
    path = generator.air_quality_report(stats, "2023", series=series)
    html = path.read_text(encoding="utf-8")
    assert_clean(html, "air quality report")
    assert "vertical column" in html


def test_pressure_report(generator):
    diagnostics = {
        "active_indicators": ["lst", "uhi", "ndbi", "ndvi_loss"],
        "dropped_indicators": ["no2", "co", "aerosol"],
        "weight_total": 0.65,
        "normalisation": {},
        "mean": 48.2, "median": 46.0, "min": 4.0, "max": 96.0, "std": 14.0,
        "high_pressure_percent": 22.5,
        "class_table": pd.DataFrame(
            {"code": [1, 2, 3, 4], "class": ["Low", "Moderate", "High", "Very High"],
             "area_km2": [120.0, 320.0, 150.0, 30.0], "percent": [19.4, 51.6, 24.2, 4.8]}
        ),
        "total_area_km2": 620.0,
    }
    sensitivity = pd.DataFrame(
        {"scheme": ["configured", "equal", "thermal_focus"],
         "mean": [48.2, 44.0, 55.1], "median": [46.0, 42.0, 53.0],
         "std": [14.0, 13.0, 16.0], "high_pressure_percent": [22.5, 19.0, 28.0],
         "note": ["", "", ""]}
    )
    path = generator.pressure_report(diagnostics, sensitivity)
    html = path.read_text(encoding="utf-8")
    assert_clean(html, "pressure report")
    assert "renormalised" in html
    assert "expert judgement" in html


def test_integrated_report(generator, area_result, accuracy_result, change_result, expansion_result):
    trends = pd.DataFrame(
        {"variable": ["built_up_km2"], "n": [12], "theil_sen_per_year": [8.4],
         "ols_per_year": [8.9], "r_squared": [0.94], "p_raw": [0.0001],
         "p_adjusted": [0.004], "mk_trend": ["increasing"], "mk_p": [0.0002],
         "percent_change": [42.0], "significant": [True], "note": [""]}
    )
    results = {
        "lulc_change": change_result,
        "urban_expansion": expansion_result,
        "lst": {"mean": 27.4, "min": 18.1, "max": 39.2},
        "uhi": {"urban_mean_c": 29.8, "rural_mean_c": 25.1, "uhi_intensity_c": 4.7},
        "env_pressure": {"mean": 48.2, "high_pressure_percent": 22.5},
        "accuracy": accuracy_result,
        "trends": trends,
        "areas": area_result,
    }
    path = generator.integrated_report(results)
    html = path.read_text(encoding="utf-8")
    assert_clean(html, "integrated report")
    assert "Key findings" in html
    assert "Built-up area grew" in html


def test_integrated_report_handles_missing_themes(generator):
    path = generator.integrated_report({})
    html = path.read_text(encoding="utf-8")
    assert_clean(html, "empty integrated report")
    assert "No class changed by more than 1 km2" not in html  # nothing supplied at all


def test_reports_are_written_into_the_configured_directory(generator, project_root, config, area_result):
    path = generator.lulc_report(area_result, None, year=2023)
    expected = project_root / config.get("storage.local.base_path") / \
        config.get("storage.local.structure")["reports"]
    assert path.parent == expected


def test_report_is_valid_standalone_html(generator, area_result):
    path = generator.lulc_report(area_result, None, year=2023)
    html = path.read_text(encoding="utf-8")
    assert html.strip().startswith("<!DOCTYPE html>")
    assert "</html>" in html
    assert "<style>" in html          # CSS inline, no external stylesheet
    assert "<link" not in html
    assert "<script" not in html
