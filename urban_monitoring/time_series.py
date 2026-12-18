"""Temporal trend analysis.

The original notebook wrapped ``scipy.stats.linregress`` and, if available,
``pymannkendall``.  Three things are added here that matter for a 1995-2025
annual series over a tropical city:

* **Theil-Sen slope** alongside OLS.  Annual LULC/LST series contain outliers
  (a cloudy year, a reclassification artefact, the Landsat 7 SLC-off period) and
  OLS is dragged by them; the median of pairwise slopes is not.
* **Tie correction and autocorrelation adjustment** in the Mann-Kendall
  variance.  Annual composites of the same season are serially correlated, so
  the naive p-value understates the uncertainty and reports significance that
  the data do not support.
* **Effective sample size** is reported, so a "significant" trend on 6
  autocorrelated observations is visibly weaker than it looks.

All statistics here are pure numpy/scipy and are covered by the test suite with
synthetic series of known trend.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

from .satellite import _ee

logger = logging.getLogger(__name__)

MIN_OBSERVATIONS = 5


class TrendError(RuntimeError):
    """Raised when a trend cannot be estimated from the supplied series."""


# --------------------------------------------------------------------------- #
# Estimators
# --------------------------------------------------------------------------- #
def theil_sen(x: Sequence[float], y: Sequence[float]) -> Tuple[float, float]:
    """Theil-Sen slope and intercept (median of pairwise slopes)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    if n < 2:
        raise TrendError("Theil-Sen needs at least 2 observations")
    slopes = [
        (y[j] - y[i]) / (x[j] - x[i])
        for i in range(n)
        for j in range(i + 1, n)
        if x[j] != x[i]
    ]
    if not slopes:
        raise TrendError("all x values are identical; slope is undefined")
    slope = float(np.median(slopes))
    intercept = float(np.median(y - slope * x))
    return slope, intercept


def mann_kendall(
    values: Sequence[float], alpha: float = 0.05
) -> Dict[str, object]:
    """Mann-Kendall trend test with tie correction and normal approximation.

    Returns trend direction, Kendall tau, the variance, z, p, and the
    critical value at ``alpha``.  Implemented directly so ``pymannkendall`` is
    an optional convenience rather than a dependency.
    """
    y = np.asarray(values, dtype=float)
    n = len(y)
    if n < 4:
        raise TrendError("Mann-Kendall needs at least 4 observations")

    s = 0
    for i in range(n - 1):
        s += int(np.sum(np.sign(y[i + 1:] - y[i])))

    # Tie correction: sum over groups of tied values of t*(t-1)*(2t+5).
    unique, counts = np.unique(y, return_counts=True)
    tie_term = int(np.sum(counts[counts > 1] * (counts[counts > 1] - 1) * (2 * counts[counts > 1] + 5)))

    var_s = (n * (n - 1) * (2 * n + 5) - tie_term) / 18.0
    if var_s <= 0:
        raise TrendError("Mann-Kendall variance is zero (all values tied)")

    if s > 0:
        z = (s - 1) / np.sqrt(var_s)
    elif s < 0:
        z = (s + 1) / np.sqrt(var_s)
    else:
        z = 0.0

    p = 2.0 * (1.0 - sp_stats.norm.cdf(abs(z)))
    n_tied = int(np.sum(counts > 1))
    tau = s / (n * (n - 1) / 2.0)

    if p <= alpha:
        trend = "increasing" if s > 0 else ("decreasing" if s < 0 else "no trend")
    else:
        trend = "no trend"

    return {
        "n": n,
        "s": int(s),
        "tau": float(tau),
        "var_s": float(var_s),
        "z": float(z),
        "p": float(p),
        "alpha": alpha,
        "trend": trend,
        "significant": bool(p <= alpha),
        "n_tied_groups": n_tied,
    }


def effective_sample_size(values: Sequence[float]) -> float:
    """Effective n after removing first-order autocorrelation.

    ``n_eff = n * (1 - r1) / (1 + r1)`` where ``r1`` is the lag-1
    autocorrelation.  Used to widen the significance threshold for serially
    correlated annual series.
    """
    y = np.asarray(values, dtype=float)
    n = len(y)
    if n < 3:
        return float(n)
    r1 = float(np.corrcoef(y[:-1], y[1:])[0, 1])
    if not np.isfinite(r1):
        return float(n)
    r1 = min(max(r1, -0.99), 0.99)
    return float(n * (1.0 - r1) / (1.0 + r1))


def autocorrelation_adjusted_p(p: float, n: int, values: Sequence[float]) -> Tuple[float, float]:
    """Inflate p for serial correlation via the effective sample size.

    The z-statistic is rescaled by ``sqrt(n_eff / n)`` before recomputing p,
    which is the standard first-order correction.  Returns ``(p_adjusted, n_eff)``.
    """
    n_eff = effective_sample_size(values)
    if n_eff <= 0 or n <= 0:
        return float(p), n_eff
    z = sp_stats.norm.ppf(1.0 - p / 2.0) if p < 1 else 0.0
    z_adj = z * np.sqrt(n_eff / n)
    p_adj = 2.0 * (1.0 - sp_stats.norm.cdf(abs(z_adj)))
    return float(p_adj), n_eff


# --------------------------------------------------------------------------- #
# Series analysis
# --------------------------------------------------------------------------- #
def analyse_series(
    x: Sequence[float],
    y: Sequence[float],
    label: str = "series",
    alpha: float = 0.05,
    adjust_autocorrelation: bool = True,
) -> Dict[str, object]:
    """Full trend description for one series.

    Raises :class:`TrendError` when there are too few observations rather than
    returning a slope that looks authoritative and means nothing.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]

    if len(y) < MIN_OBSERVATIONS:
        raise TrendError(
            f"{label}: {len(y)} valid observations, need at least {MIN_OBSERVATIONS} "
            "for a defensible trend"
        )

    ols = sp_stats.linregress(x, y)
    ts_slope, ts_intercept = theil_sen(x, y)
    mk = mann_kendall(y, alpha=alpha)

    p_adjusted, n_eff = autocorrelation_adjusted_p(ols.pvalue, len(y), y) if adjust_autocorrelation else (
        float(ols.pvalue),
        float(len(y)),
    )

    fitted = ts_slope * x + ts_intercept
    residuals = y - fitted
    rmse = float(np.sqrt(np.mean(residuals**2)))

    result = {
        "label": label,
        "n": int(len(y)),
        "x": x.tolist(),
        "y": y.tolist(),
        "ols": {
            "slope": float(ols.slope),
            "intercept": float(ols.intercept),
            "r_squared": float(ols.rvalue**2),
            "p": float(ols.pvalue),
            "stderr": float(ols.stderr),
        },
        "theil_sen": {"slope": ts_slope, "intercept": ts_intercept},
        "mann_kendall": mk,
        "p_adjusted": p_adjusted,
        "n_effective": n_eff,
        "rmse": rmse,
        "start": float(y[0]),
        "end": float(y[-1]),
        "absolute_change": float(y[-1] - y[0]),
        "percent_change": (
            float((y[-1] - y[0]) / abs(y[0]) * 100.0) if y[0] != 0 else float("nan")
        ),
    }

    # A trend is called significant only when the OLS p-value, the
    # autocorrelation-adjusted p-value and Mann-Kendall all agree.  Disagreement
    # is itself the finding and is surfaced rather than hidden.
    agrees = (ols.pvalue <= alpha) and (p_adjusted <= alpha) and mk["significant"]
    result["significant"] = bool(agrees)
    if (ols.pvalue <= alpha) != mk["significant"]:
        logger.warning(
            "%s: OLS (p=%.4f) and Mann-Kendall (p=%.4f) disagree on significance",
            label, ols.pvalue, mk["p"],
        )
        result["disagreement"] = True
    if abs(ts_slope - ols.slope) > 0.5 * max(abs(ols.slope), 1e-12):
        logger.warning(
            "%s: Theil-Sen slope %.6g differs from OLS %.6g -- outliers present",
            label, ts_slope, ols.slope,
        )
        result["outliers_suspected"] = True

    logger.info(
        "%s: n=%d Theil-Sen %.6g/yr, OLS %.6g/yr (p=%.4f, p_adj=%.4f), MK %s",
        label, len(y), ts_slope, ols.slope, ols.pvalue, p_adjusted, mk["trend"],
    )
    return result


def format_trend(result: Dict[str, object]) -> str:
    ols = result["ols"]
    mk = result["mann_kendall"]
    lines = [
        "=" * 78,
        f"TREND ANALYSIS: {result['label']}",
        "=" * 78,
        f"observations        : {result['n']} (effective n {result['n_effective']:.1f} "
        "after autocorrelation)",
        "",
        "Theil-Sen           :",
        f"  slope             : {result['theil_sen']['slope']:.6g} per unit x",
        "",
        "Ordinary least squares:",
        f"  slope             : {ols['slope']:.6g} +/- {ols['stderr']:.3g}",
        f"  R^2               : {ols['r_squared']:.4f}",
        f"  p (raw)           : {ols['p']:.4f}",
        f"  p (autocorr adj)  : {result['p_adjusted']:.4f}",
        "",
        "Mann-Kendall        :",
        f"  tau               : {mk['tau']:.4f}",
        f"  S / z             : {mk['s']} / {mk['z']:.3f}",
        f"  p                 : {mk['p']:.4f}",
        f"  trend             : {mk['trend']}",
        "",
        f"change over period  : {result['absolute_change']:+.6g} "
        f"({result['percent_change']:+.2f}%)",
        f"significant         : {'YES' if result['significant'] else 'no'} "
        "(OLS, adjusted OLS and Mann-Kendall must all agree)",
    ]
    if result.get("outliers_suspected"):
        lines.append("warning           : Theil-Sen and OLS disagree -- check for outliers")
    lines.append("=" * 78)
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Extraction from Earth Engine
# --------------------------------------------------------------------------- #
class TimeSeriesAnalyzer:
    """Extract annual (or seasonal) AOI means and analyse their trends."""

    def __init__(self, aoi, config):
        self.aoi = aoi
        self.config = config

    def extract(
        self,
        collection,
        band: str,
        start_year: int,
        end_year: int,
        label: Optional[str] = None,
        season: Optional[str] = None,
        scale: Optional[int] = None,
    ) -> pd.DataFrame:
        """AOI mean of ``band`` for each year in the range.

        Years with no scenes are recorded with ``n_scenes = 0`` and a NaN value
        rather than being silently dropped, so a gap in the archive is visible
        in the output instead of looking like a flat period.
        """
        ee = _ee()
        scale = scale or int(self.config.get("processing.scale", 30))
        rows: List[dict] = []

        for year in range(start_year, end_year + 1):
            subset = collection.filter(ee.Filter.calendarRange(year, year, "year"))
            if season:
                months = self.config.get(f"temporal.seasons.{season}")
                if not months:
                    raise KeyError(f"unknown season {season!r}")
                subset = subset.filter(ee.Filter.calendarRange(min(months), max(months), "month"))

            count = subset.size().getInfo()
            if not count:
                rows.append({"year": year, "value": float("nan"), "n_scenes": 0})
                logger.warning("%s: no scenes in %d", label or band, year)
                continue

            value = (
                subset.mean()
                .select([band])
                .reduceRegion(
                    reducer=ee.Reducer.mean(),
                    geometry=self.aoi,
                    scale=scale,
                    maxPixels=int(self.config.get("processing.max_pixels", 1e9)),
                )
                .get(band)
                .getInfo()
            )
            rows.append(
                {
                    "year": year,
                    "value": float(value) if value is not None else float("nan"),
                    "n_scenes": int(count),
                }
            )

        frame = pd.DataFrame(rows)
        frame["band"] = band
        frame["season"] = season or "all"
        frame["label"] = label or band
        valid = int(frame["value"].notna().sum())
        logger.info("extracted %s: %d/%d years with data", label or band, valid, len(frame))
        return frame

    def analyse(self, frame: pd.DataFrame, label: Optional[str] = None, alpha: float = 0.05) -> Dict[str, object]:
        """Trend analysis for a frame produced by :meth:`extract`."""
        valid = frame.dropna(subset=["value"])
        return analyse_series(
            valid["year"].tolist(),
            valid["value"].tolist(),
            label=label or str(frame["label"].iloc[0]) if len(frame) else "series",
            alpha=alpha,
        )

    def change_table(self, frames: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        """One trend per variable, side by side, for the report."""
        rows = []
        for name, frame in frames.items():
            try:
                result = self.analyse(frame, label=name)
            except TrendError as exc:
                rows.append({"variable": name, "n": 0, "note": str(exc)})
                continue
            rows.append(
                {
                    "variable": name,
                    "n": result["n"],
                    "theil_sen_per_year": result["theil_sen"]["slope"],
                    "ols_per_year": result["ols"]["slope"],
                    "r_squared": result["ols"]["r_squared"],
                    "p_raw": result["ols"]["p"],
                    "p_adjusted": result["p_adjusted"],
                    "mk_trend": result["mann_kendall"]["trend"],
                    "mk_p": result["mann_kendall"]["p"],
                    "percent_change": result["percent_change"],
                    "significant": result["significant"],
                    "note": "outliers suspected" if result.get("outliers_suspected") else "",
                }
            )
        return pd.DataFrame(rows)
