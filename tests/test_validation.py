"""System validation.

The original notebook documented `system_validator.validate_all()` as step 3 of
its quick start and repeated it in the closing banner, but never defined the
class.  These tests exercise the real one, with the Earth Engine checks turned
off so they run without credentials.
"""

from __future__ import annotations

from urban_monitoring.validation import (
    OPTIONAL_PACKAGES,
    REQUIRED_PACKAGES,
    SystemValidator,
    ValidationReport,
    _wrap,
)


def test_validator_exists_and_is_callable():
    """Regression: the documented entry point did not exist."""
    assert callable(SystemValidator.validate_all)


def test_validate_all_without_gee(project_root, config, aoi_file):
    from urban_monitoring.aoi import AOIManager

    config.set("aoi.path", "data/Addis_Ababa.shp")
    aoi = AOIManager(aoi_file, config).load()

    validator = SystemValidator(config, project_root=project_root, aoi=aoi, require_gee=False)
    report = validator.validate_all(start_year=2020, end_year=2023)

    assert isinstance(report, ValidationReport)
    assert report.failed == 0, report.as_text()
    skipped = sum(1 for r in report.results if r.status == "SKIP")
    assert report.passed + report.warnings + skipped == len(report.results)
    assert any(r.name == "Study area geometry" for r in report.results)
    assert any(r.name == "Product catalogue" for r in report.results)


def test_gee_checks_are_skipped_not_failed_when_not_required(project_root, config):
    validator = SystemValidator(config, project_root=project_root, require_gee=False)
    report = validator.validate_all()
    gee = [r for r in report.results if r.name.startswith("Earth Engine")]
    assert gee, "the GEE checks should still be reported"
    assert all(r.status == "SKIP" for r in gee)


def test_missing_aoi_file_is_a_failure(project_root, config):
    config.set("aoi.path", "data/nothing_here.shp")
    validator = SystemValidator(config, project_root=project_root, require_gee=False)
    report = validator.validate_all()
    named = {r.name: r for r in report.results}
    assert named["Study area file"].status == "FAIL"
    assert report.ok is False


def test_broken_config_is_reported_as_a_failure(project_root, config):
    config.set("analysis.validation_split", 5)
    validator = SystemValidator(config, project_root=project_root, require_gee=False)
    report = validator.validate_all()
    named = {r.name: r for r in report.results}
    assert named["Configuration"].status == "FAIL"


def test_a_check_that_raises_is_recorded_not_propagated(project_root, config):
    validator = SystemValidator(config, project_root=project_root, require_gee=False)

    def boom():
        raise RuntimeError("deliberate")

    result = validator.run("exploding check", boom)
    assert result.status == "FAIL"
    assert "deliberate" in result.detail


def test_check_status_conventions(project_root, config):
    validator = SystemValidator(config, project_root=project_root, require_gee=False)
    assert validator.run("true", lambda: True).status == "PASS"
    assert validator.run("false", lambda: False).status == "FAIL"
    assert validator.run("none", lambda: None).status == "SKIP"
    result = validator.run("tuple", lambda: ("WARN", "soft problem"))
    assert result.status == "WARN" and result.detail == "soft problem"


def test_report_text_lists_every_check(project_root, config):
    validator = SystemValidator(config, project_root=project_root, require_gee=False)
    report = validator.validate_all()
    text = report.as_text()
    for result in report.results:
        assert result.name in text
    assert "checks:" in text


def test_report_frame(project_root, config):
    validator = SystemValidator(config, project_root=project_root, require_gee=False)
    frame = validator.validate_all().as_frame()
    assert {"name", "status", "detail", "elapsed"} <= set(frame.columns)


def test_rasterio_is_not_required():
    """Regression: rasterio was required=True but never imported, and a missing
    required package made check_environment() call sys.exit(1)."""
    assert "rasterio" not in REQUIRED_PACKAGES
    assert "rasterio" in OPTIONAL_PACKAGES


def test_wrap():
    assert _wrap("one two three", 7) == ["one two", "three"]
    assert _wrap("", 10) == []
