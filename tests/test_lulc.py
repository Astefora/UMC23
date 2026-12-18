"""Change detection, reference-data validation and product ids.

The Earth Engine round-trips in this module need credentials, so they are
covered by the notebook run rather than here.  What is tested is the arithmetic
that turns a histogram into areas, gain/loss statistics and growth rates -- the
part that silently produces wrong numbers if it is wrong.
"""

from __future__ import annotations

import numpy as np
import pytest

from urban_monitoring.lulc import (
    LULCChangeDetector,
    ReferenceData,
    ReferenceDataError,
)
from urban_monitoring.storage import make_product_id


@pytest.fixture
def detector(config):
    d = LULCChangeDetector.__new__(LULCChangeDetector)
    d.config = config
    d.aoi = None
    return d


# --------------------------------------------------------------------------- #
# Transition codes
# --------------------------------------------------------------------------- #
def test_transition_codes_are_unique_for_six_classes(detector):
    codes = {detector.transition_code(a, b) for a in detector.config.class_values
             for b in detector.config.class_values}
    assert len(codes) == 36


def test_transition_code_round_trips(detector):
    for a in range(1, 7):
        for b in range(1, 7):
            assert detector.decode_transition(detector.transition_code(a, b)) == (a, b)


def test_transition_code_base_supports_more_than_nine_classes(detector):
    """The original used *10, which collides as soon as there are 10 classes."""
    assert LULCChangeDetector.CODE_BASE >= 100
    assert detector.decode_transition(detector.transition_code(10, 11)) == (10, 11)


# --------------------------------------------------------------------------- #
# Change statistics
# --------------------------------------------------------------------------- #
THREE = dict(class_values=[1, 2, 3], class_names=["A", "B", "C"])


def test_change_statistics_are_consistent(detector):
    matrix = np.array(
        [
            [100.0, 10.0, 5.0],   # class 1: keeps 100, loses 15
            [20.0, 80.0, 0.0],    # class 2: keeps 80, loses 0
            [0.0, 5.0, 60.0],     # class 3: keeps 60
        ]
    )
    stats = detector.change_statistics(matrix, **THREE)

    # Persistence is the diagonal.
    assert list(stats["persistence_km2"]) == [100.0, 80.0, 60.0]
    # Loss is the row sum minus the diagonal.
    assert list(stats["gross_loss_km2"]) == pytest.approx([15.0, 20.0, 5.0])
    # Gain is the column sum minus the diagonal.
    assert list(stats["gross_gain_km2"]) == pytest.approx([20.0, 15.0, 5.0])
    # Net is gain minus loss.
    assert list(stats["net_change_km2"]) == pytest.approx([5.0, -5.0, 0.0])


def test_gain_and_loss_balance_across_classes(detector):
    """Total gain must equal total loss: area is conserved."""
    rng = np.random.default_rng(1)
    matrix = np.abs(rng.normal(50, 20, size=(6, 6)))
    stats = detector.change_statistics(matrix)
    assert stats["gross_gain_km2"].sum() == pytest.approx(stats["gross_loss_km2"].sum())
    assert stats["net_change_km2"].sum() == pytest.approx(0.0, abs=1e-9)


def test_no_change_gives_zero_net(detector):
    matrix = np.diag([100.0, 200.0, 50.0])
    stats = detector.change_statistics(matrix, **THREE)
    assert np.allclose(stats["net_change_km2"], 0.0)
    assert np.allclose(stats["gross_gain_km2"], 0.0)
    assert stats["area_t1_km2"].tolist() == [100.0, 200.0, 50.0]


def test_percent_change_is_relative_to_the_start(detector):
    matrix = np.array([[50.0, 50.0], [0.0, 100.0]])
    stats = detector.change_statistics(matrix, class_values=[1, 2], class_names=["A", "B"])
    # Class 2 goes from 100 to 150.
    assert stats["percent_change"].iloc[1] == pytest.approx(50.0)


# --------------------------------------------------------------------------- #
# Growth rates
# --------------------------------------------------------------------------- #
def test_annual_rates_are_interval_normalised(detector):
    stats = detector.change_statistics(np.array([[100.0, 0.0], [21.0, 100.0]]),
                                       class_values=[1, 2], class_names=["A", "B"])
    short = detector.annual_rates(stats, 2020, 2021)
    long = detector.annual_rates(stats, 2010, 2020)

    # Same absolute change, so the 10-year interval must report a much lower rate.
    assert short["cagr_percent"].iloc[0] > long["cagr_percent"].iloc[0]
    assert long["interval_years"].iloc[0] == 10


def test_cagr_matches_the_closed_form(detector):
    # 100 km2 of class 1 turns into class 2, so class 2 goes from 100 to 200.
    stats = detector.change_statistics(np.array([[0.0, 100.0], [0.0, 100.0]]),
                                       class_values=[1, 2], class_names=["A", "B"])
    assert stats["area_t1_km2"].iloc[1] == 100.0
    assert stats["area_t1_km2"].iloc[1] + stats["net_change_km2"].iloc[1] == 200.0
    rates = detector.annual_rates(stats, 2010, 2020)
    expected = ((200.0 / 100.0) ** (1 / 10) - 1) * 100
    assert rates["cagr_percent"].iloc[1] == pytest.approx(expected)
    # Class 1 is fully converted away, so its rate is -100% per year.
    assert rates["cagr_percent"].iloc[0] == pytest.approx(-100.0)


def test_cagr_is_nan_when_the_start_area_is_zero(detector):
    stats = detector.change_statistics(np.array([[0.0, 0.0], [10.0, 10.0]]),
                                       class_values=[1, 2], class_names=["A", "B"])
    rates = detector.annual_rates(stats, 2010, 2020)
    assert np.isnan(rates["cagr_percent"].iloc[0])


# --------------------------------------------------------------------------- #
# Reference data validation
# --------------------------------------------------------------------------- #
def test_rejects_labels_outside_the_class_scheme(config):
    with pytest.raises(ReferenceDataError, match="not in the class scheme"):
        ReferenceData.validate_labels([1, 2, 99], config)


def test_rejects_empty_reference(config):
    with pytest.raises(ReferenceDataError, match="empty"):
        ReferenceData.validate_labels([], config)


def test_accepts_valid_labels(config):
    ReferenceData.validate_labels([1, 2, 3, 4, 5, 6], config)


def test_template_is_written_with_the_right_schema(config, tmp_path):
    path = ReferenceData.write_template(tmp_path / "ref.gpkg", config, rows=12)
    import geopandas as gpd

    gdf = gpd.read_file(path)
    assert len(gdf) == 12
    assert "class" in gdf.columns
    assert set(gdf["class"]).issubset(set(config.class_values))
    assert str(gdf.crs) == "EPSG:4326"


# --------------------------------------------------------------------------- #
# Product ids
# --------------------------------------------------------------------------- #
def test_product_id_is_deterministic_and_uppercase():
    a = make_product_id("lulc", "landsat", "classification", 2023)
    b = make_product_id("lulc", "landsat", "classification", 2023)
    assert a == b == "LULC_LANDSAT_CLASSIFICATION_2023"


def test_product_id_includes_reducer_and_band_combo():
    pid = make_product_id("satellite", "landsat", "composite", 2023,
                          reducer="median", band_combo="truecolor")
    assert "MEDIAN" in pid and "TRUECOLOR" in pid


def test_product_id_skips_empty_extras():
    assert make_product_id("lulc", "landsat", "classification", 2023, reducer=None) == \
        "LULC_LANDSAT_CLASSIFICATION_2023"
