"""Configuration loading and dotted-path access.

These tests are written against the two defects found in the original
notebook's Configuration class: get() stripped the leading path segment so the
whole storage tree was unreachable, and __init__ crashed on a fresh project
directory.
"""

from __future__ import annotations

import pytest
import yaml

from urban_monitoring.configuration import (
    Configuration,
    ConfigurationError,
    deep_merge,
    resolve_project_root,
)


def test_init_creates_config_dir_on_fresh_root(tmp_path):
    """Regression: mkdir without parents=True raised FileNotFoundError."""
    root = tmp_path / "does" / "not" / "exist"
    config = Configuration(root)
    assert config.config_dir.is_dir()
    assert config.config_dir == root / "config"


def test_load_all_writes_defaults(project_root):
    Configuration(project_root).load_all()
    for filename in Configuration.FILES:
        assert (project_root / "config" / filename).exists()


def test_get_reaches_the_storage_tree(config):
    """Regression: get('storage.drive.enabled') returned None."""
    assert config.get("storage.drive.enabled") is False
    assert config.get("storage.drive.folder") == "Addis_Ababa_Urban_Monitoring"
    assert config.get("storage.local.base_path") == "outputs"


def test_get_reaches_main_and_classes(config):
    assert config.get("analysis.rf_trees") == 200
    assert config.get("processing.cloud_threshold") == 20
    assert config.get("project.study_area") == "Addis Ababa, Ethiopia"
    assert config.get("lulc_classes.1.name") == "Built-up"
    assert config.get("sensors.sentinel2.start_year") == 2015


def test_get_missing_key_returns_default(config):
    assert config.get("storage.drive.nonexistent") is None
    assert config.get("storage.drive.nonexistent", "fallback") == "fallback"
    assert config.get("no.such.path", 42) == 42


def test_get_returns_real_false_not_default(config):
    """A stored False must not be mistaken for 'missing'."""
    assert config.get("storage.drive.enabled", True) is False


def test_require_raises_on_missing(config):
    with pytest.raises(ConfigurationError, match="required configuration key missing"):
        config.require("analysis.no_such_key")


def test_typed_class_views(config):
    classes = config.lulc_classes
    assert list(classes) == [1, 2, 3, 4, 5, 6]
    assert config.class_names[0] == "Built-up"
    assert config.urban_class_value == 1
    assert config.rural_class_values == [2, 3, 4]
    assert len(config.class_palette) == 6


def test_validate_rejects_bad_split(config):
    config.set("analysis.validation_split", 1.5)
    with pytest.raises(ConfigurationError, match="validation_split"):
        config.validate()


def test_validate_rejects_bad_cloud_threshold(config):
    config.set("processing.cloud_threshold", 140)
    with pytest.raises(ConfigurationError, match="cloud_threshold"):
        config.validate()


def test_validate_rejects_weights_that_do_not_sum_to_one(config):
    config.set("environmental_pressure.weights", {"lst": 0.5, "no2": 0.2})
    with pytest.raises(ConfigurationError, match="weights"):
        config.validate()


def test_user_file_overrides_defaults_without_losing_them(tmp_path):
    """A partial config.yaml must fill gaps from defaults, not replace them."""
    root = tmp_path / "proj"
    (root / "config").mkdir(parents=True)
    (root / "config" / "config.yaml").write_text(
        yaml.safe_dump({"processing": {"cloud_threshold": 35}}), encoding="utf-8"
    )
    config = Configuration(root).load_all()
    assert config.get("processing.cloud_threshold") == 35
    # Untouched keys survive the override.
    assert config.get("processing.scale") == 30
    assert config.get("analysis.rf_trees") == 200


def test_invalid_yaml_raises(tmp_path):
    root = tmp_path / "proj"
    (root / "config").mkdir(parents=True)
    (root / "config" / "config.yaml").write_text("project: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="not valid YAML"):
        Configuration(root).load_all()


def test_environment_override(tmp_path, monkeypatch):
    monkeypatch.setenv("URBAN_GEE_PROJECT", "my-gee-project")
    monkeypatch.setenv("URBAN_CLOUD_THRESHOLD", "12.5")
    config = Configuration(tmp_path / "proj").load_all()
    assert config.get("gee.project") == "my-gee-project"
    assert config.get("processing.cloud_threshold") == 12.5


def test_resolve_project_root_from_env(tmp_path, monkeypatch):
    monkeypatch.setenv("URBAN_PROJECT_ROOT", str(tmp_path / "elsewhere"))
    assert resolve_project_root() == (tmp_path / "elsewhere").resolve()


def test_ensure_output_dirs(config, project_root):
    created = config.ensure_output_dirs()
    assert set(created) >= {"satellite", "lulc", "lst", "uhi", "air_quality", "reports"}
    for path in created.values():
        assert path.is_dir()
    # Catalogue directory too.
    assert (project_root / "metadata").is_dir()


def test_deep_merge_is_not_destructive():
    base = {"a": {"b": 1, "c": 2}, "d": 3}
    merged = deep_merge(base, {"a": {"c": 99}, "e": 4})
    assert merged == {"a": {"b": 1, "c": 99}, "d": 3, "e": 4}
    assert base == {"a": {"b": 1, "c": 2}, "d": 3}


def test_summary_renders(config):
    text = config.summary()
    assert "Addis Ababa" in text
    assert "LULC classes" in text
