"""Run plan validation and data-source coverage."""

from __future__ import annotations

from urban_monitoring.control import RunPlan


def test_test_mode_is_a_sane_default():
    plan = RunPlan.test()
    errors, _ = plan.validate()
    assert errors == []
    assert plan.end_year - plan.start_year <= 3
    assert plan.download_local is False
    assert plan.export_drive is False


def test_historical_mode_enables_everything():
    plan = RunPlan.historical(1995, 2024)
    assert plan.mode == "historical"
    assert plan.generate_reports is True
    assert all(plan.themes.values())


def test_reversed_years_is_an_error():
    plan = RunPlan.test()
    plan.start_year, plan.end_year = 2024, 2020
    errors, _ = plan.validate()
    assert any("after end_year" in e for e in errors)


def test_theme_dependencies_are_enforced():
    plan = RunPlan.test()
    plan.themes.update({"lulc": False, "lulc_change": True, "urban_expansion": True})
    errors, _ = plan.validate()
    assert any("'lulc_change'" in e for e in errors)
    assert any("'urban_expansion'" in e for e in errors)


def test_uhi_requires_lst_and_lulc():
    plan = RunPlan.test()
    plan.themes.update({"lst": False, "lulc": False, "uhi": True})
    errors, _ = plan.validate()
    assert any("'uhi'" in e for e in errors)


def test_window_before_landsat_is_an_error():
    plan = RunPlan(mode="historical", start_year=1970, end_year=1975)
    errors, _ = plan.validate()
    assert any("no Landsat mission" in e for e in errors)


def test_sentinel2_warning_for_a_pre_2015_window():
    plan = RunPlan(mode="historical", start_year=2000, end_year=2005)
    plan.themes.update({"lulc_change": False, "urban_expansion": False, "uhi": False})
    _, warnings = plan.validate()
    assert any("Sentinel-2 starts" in w for w in warnings)


def test_air_quality_warning_for_a_pre_2018_window():
    plan = RunPlan(mode="historical", start_year=2010, end_year=2012,
                   themes={"air_quality": True})
    _, warnings = plan.validate()
    assert any("2018" in w for w in warnings)


def test_landsat7_slc_off_is_flagged():
    plan = RunPlan(mode="historical", start_year=2000, end_year=2023,
                   themes={"lulc": True})
    _, warnings = plan.validate()
    assert any("SLC failure" in w for w in warnings)

    plan.exclude_l7_slc_off = True
    _, warnings = plan.validate()
    assert not any("SLC failure" in w for w in warnings)


def test_drive_export_flag_conflicts_with_disabled_config(project_root, config):
    plan = RunPlan.test()
    plan.export_drive = True
    _, warnings = plan.validate(config)
    assert any("storage.drive.enabled" in w for w in warnings)


def test_update_mode_without_a_history_is_warned(project_root, config):
    from urban_monitoring.storage import ProductCatalog

    ProductCatalog(project_root, config)
    plan = RunPlan.update(2020, 2024)
    _, warnings = plan.validate(config)
    assert any("historical pass first" in w for w in warnings)


def test_coverage_lists_real_windows():
    plan = RunPlan(mode="historical", start_year=2015, end_year=2023)
    rows = plan.coverage()
    assert rows, "coverage should not be empty for a modern window"
    labels = {r["source"] for r in rows}
    assert any("Landsat 8" in label for label in labels)
    assert any("Landsat 9" in label for label in labels)
    assert any("Sentinel-2" in label for label in labels)
    # Landsat 7 is clipped to the requested window here, not carried past it.
    l7 = next(r for r in rows if "Landsat 7" in r["source"])
    assert l7["to"] == "2024-01-01"


def test_coverage_clips_landsat7_to_its_real_end():
    plan = RunPlan(mode="historical", start_year=2020, end_year=2026)
    rows = plan.coverage()
    by_source = {r["source"]: r for r in rows}
    assert "Landsat 7 ETM+" in by_source
    assert by_source["Landsat 7 ETM+"]["to"] == "2024-01-20"
    assert by_source["Landsat 8 OLI/TIRS"]["to"] == "2027-01-01"


def test_coverage_is_empty_when_nothing_is_selected():
    plan = RunPlan(mode="historical", start_year=1970, end_year=1975)
    assert plan.coverage() == []


def test_as_text_renders(project_root, config):
    plan = RunPlan.test()
    text = plan.as_text()
    assert "RUN PLAN" in text
    assert "mode" in text
    assert "Landsat" in text


def test_unknown_mode_is_an_error():
    plan = RunPlan.test()
    plan.mode = "yolo"
    errors, _ = plan.validate()
    assert any("unknown mode" in e for e in errors)


def test_enabled_views():
    plan = RunPlan.test()
    assert "landsat" in plan.enabled_sensors
    assert "lulc" in plan.enabled_themes
    plan.sensors["landsat"] = False
    assert "landsat" not in plan.enabled_sensors
