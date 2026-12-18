"""Trend estimators on synthetic series with known answers."""

from __future__ import annotations

import numpy as np
import pytest

from urban_monitoring.time_series import (
    TrendError,
    analyse_series,
    autocorrelation_adjusted_p,
    effective_sample_size,
    mann_kendall,
    theil_sen,
)


def test_theil_sen_recovers_an_exact_line():
    x = list(range(10))
    y = [2.0 * v + 5.0 for v in x]
    slope, intercept = theil_sen(x, y)
    assert slope == pytest.approx(2.0)
    assert intercept == pytest.approx(5.0)


def test_theil_sen_ignores_a_single_outlier_that_moves_ols():
    x = list(range(10))
    y = [2.0 * v for v in x]
    y[9] = 500.0  # gross outlier at the end

    ts_slope, _ = theil_sen(x, y)
    from scipy import stats as sp_stats

    ols = sp_stats.linregress(x, y)

    assert ts_slope == pytest.approx(2.0)
    assert abs(ols.slope - 2.0) > 10.0
    # The point of carrying both estimators.
    assert abs(ts_slope - ols.slope) > 10.0


def test_theil_sen_needs_two_points():
    with pytest.raises(TrendError):
        theil_sen([1], [1])


def test_theil_sen_rejects_identical_x():
    with pytest.raises(TrendError, match="identical"):
        theil_sen([3, 3, 3], [1, 2, 3])


def test_mann_kendall_detects_a_monotonic_increase():
    result = mann_kendall(list(range(20)))
    assert result["trend"] == "increasing"
    assert result["significant"] is True
    assert result["tau"] == pytest.approx(1.0)
    assert result["p"] < 0.001


def test_mann_kendall_detects_a_monotonic_decrease():
    result = mann_kendall(list(range(20, 0, -1)))
    assert result["trend"] == "decreasing"
    assert result["tau"] == pytest.approx(-1.0)


def test_mann_kendall_calls_a_flat_series_no_trend():
    # Almost all values tied, so S is zero but the tie-corrected variance is not.
    result = mann_kendall([5.0, 5.0, 5.0, 4.9, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0])
    assert result["s"] == 0 or result["trend"] == "no trend"
    assert result["significant"] is False


def test_mann_kendall_rejects_an_all_tied_series():
    with pytest.raises(TrendError, match="all values tied"):
        mann_kendall([5.0] * 15)


def test_mann_kendall_handles_ties_without_crashing():
    result = mann_kendall([1, 1, 2, 2, 3, 3, 4, 4, 5, 5])
    assert result["n_tied_groups"] > 0
    assert result["var_s"] > 0
    assert result["trend"] == "increasing"


def test_mann_kendall_needs_four_points():
    with pytest.raises(TrendError):
        mann_kendall([1, 2, 3])


def test_effective_sample_size_shrinks_for_autocorrelated_series():
    independent = np.random.default_rng(0).normal(size=50)
    # Strongly autocorrelated random walk.
    walk = np.cumsum(np.random.default_rng(1).normal(size=50))
    assert effective_sample_size(independent) > effective_sample_size(walk)
    assert effective_sample_size(walk) < 50


def test_autocorrelation_adjustment_inflates_p_for_a_random_walk():
    rng = np.random.default_rng(2)
    walk = np.cumsum(rng.normal(size=40))
    from scipy import stats as sp_stats

    ols = sp_stats.linregress(range(40), walk)
    p_adj, n_eff = autocorrelation_adjusted_p(ols.pvalue, 40, walk)
    assert n_eff < 40
    assert p_adj >= ols.pvalue


def test_analyse_series_reports_a_real_trend():
    x = list(range(1995, 2016))
    y = [0.4 * v + np.random.default_rng(v).normal(0, 0.05) for v in range(len(x))]
    result = analyse_series(x, y, label="built_up_km2")
    assert result["significant"] is True
    assert result["theil_sen"]["slope"] == pytest.approx(0.4, abs=0.05)
    assert result["n"] == 21


def test_analyse_series_reports_no_trend_for_noise():
    rng = np.random.default_rng(3)
    result = analyse_series(list(range(20)), rng.normal(size=20).tolist(), label="noise")
    assert result["significant"] is False


def test_analyse_series_drops_nan_years():
    x = list(range(2000, 2010))
    y = [float("nan")] * 3 + [1.0 * v for v in range(7)]
    result = analyse_series(x, y, label="gappy")
    assert result["n"] == 7


def test_analyse_series_refuses_a_short_series():
    with pytest.raises(TrendError, match="need at least"):
        analyse_series([2020, 2021, 2022], [1.0, 2.0, 3.0], label="too short")


def test_analyse_series_flags_outliers():
    # The spike sits at the END of the series, where it has high leverage on the
    # OLS slope. (Placed in the middle it would move the intercept and leave the
    # slope untouched, so neither estimator would notice it.)
    x = list(range(15))
    y = [1.0 * v for v in range(15)]
    y[-1] = 400.0
    result = analyse_series(x, y, label="spiky")
    assert result.get("outliers_suspected") is True
    # Theil-Sen shrugs off the spike; OLS is dragged by it.
    assert abs(result["theil_sen"]["slope"] - 1.0) < 0.2
    assert result["ols"]["slope"] > 5.0


def test_significance_requires_all_three_tests_to_agree():
    """A trend is only called significant when OLS, adjusted OLS and MK agree."""
    x = list(range(2015, 2021))          # only 6 points
    y = [1.0, 1.2, 0.9, 1.1, 1.0, 1.3]   # weak, noisy rise
    result = analyse_series(x, y, label="short")
    mk_sig = result["mann_kendall"]["significant"]
    adj_sig = result["p_adjusted"] <= 0.05
    ols_sig = result["ols"]["p"] <= 0.05
    assert result["significant"] is (mk_sig and adj_sig and ols_sig)
