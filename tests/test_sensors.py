"""Sensor registry and mission windowing.

The regression that matters here: the original notebook selected Landsat 7 for
every request because `start_year <= 2022 or end_year >= 1999` is always true.
"""

from __future__ import annotations

import pytest

from urban_monitoring.sensors import (
    AIR_QUALITY,
    LANDSAT_MISSIONS,
    SENTINEL2,
    air_quality_window,
    mission_for_key,
    select_landsat_missions,
    sentinel2_window,
)


def keys(start, end):
    return [m.key for m, _, _ in select_landsat_missions(start, end)]


def test_landsat7_is_not_selected_for_a_2024_request():
    """Regression: LE07 ends 2024-01-20 and must not carry a whole 2024 window."""
    assert "L7" not in keys("2024-02-01", "2025-01-01")


def test_landsat7_is_not_selected_for_a_pre_1999_request():
    """Regression: LE07 starts 1999-05-28."""
    assert "L7" not in keys("1995-01-01", "1996-01-01")
    assert keys("1995-01-01", "1996-01-01") == ["L5"]


def test_landsat7_window_is_clipped_to_its_availability():
    windows = {m.key: (lo, hi) for m, lo, hi in select_landsat_missions("2020-01-01", "2025-01-01")}
    assert windows["L7"][1] == "2024-01-20"
    assert windows["L8"][1] == "2025-01-01"


def test_landsat9_only_from_2021():
    assert "L9" not in keys("2020-01-01", "2021-01-01")
    assert "L9" in keys("2022-01-01", "2023-01-01")


def test_full_history_selects_every_mission():
    assert keys("1990-01-01", "2025-01-01") == ["L5", "L7", "L8", "L9"]


def test_landsat5_window_ends_at_its_decommissioning():
    windows = {m.key: (lo, hi) for m, lo, hi in select_landsat_missions("1990-01-01", "2020-01-01")}
    assert windows["L5"][1] == "2012-05-06"


def test_window_before_every_mission_returns_nothing():
    assert select_landsat_missions("1970-01-01", "1972-01-01") == []


def test_sentinel2_window_clipped():
    assert sentinel2_window("2010-01-01", "2016-01-01") == ("2015-06-23", "2016-01-01")
    assert sentinel2_window("2010-01-01", "2014-01-01") is None
    assert sentinel2_window("2020-01-01", "2021-01-01") == ("2020-01-01", "2021-01-01")


def test_air_quality_window_clipped():
    assert air_quality_window("2015-01-01", "2019-01-01", "NO2") == ("2018-07-10", "2019-01-01")
    assert air_quality_window("2015-01-01", "2017-01-01", "NO2") is None


def test_landsat57_and_89_have_distinct_band_maps():
    """The band rename must be per-mission; L5/L7 start at SR_B1, L8/L9 at SR_B2."""
    l5 = mission_for_key("L5")
    l8 = mission_for_key("L8")
    assert l5.optical[0] == "SR_B1"
    assert l8.optical[0] == "SR_B2"
    assert l5.common == l8.common
    assert l5.thermal == "ST_B6"
    assert l8.thermal == "ST_B10"


def test_every_mission_maps_onto_the_same_common_schema():
    for mission in LANDSAT_MISSIONS:
        assert len(mission.optical) == len(mission.common)
        assert set(mission.common) == {"blue", "green", "red", "nir", "swir1", "swir2"}


def test_sentinel2_has_no_thermal_band():
    """UHI/LST are Landsat-only; the registry must say so."""
    assert SENTINEL2.thermal is None
    assert "thermal" not in SENTINEL2.all_common_bands


def test_sentinel2_common_bands_include_red_edge():
    assert {"rededge1", "rededge2", "rededge3", "rededge4"} <= set(SENTINEL2.common)


def test_unknown_mission_key_raises():
    with pytest.raises(KeyError):
        mission_for_key("L11")


def test_air_quality_registry_is_complete():
    for product, spec in AIR_QUALITY.items():
        assert spec["band"], product
        assert spec["scale"] >= 1000, f"{product} should reduce at native scale, not 1000 m"
        assert spec["start"] == "2018-07-10"
