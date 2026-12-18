"""Integrated environmental pressure index.

Corrections over the original notebook
--------------------------------------
* ``_normalize_to_unit`` divided by ``max - min`` with no guard, so a uniform
  subset produced a division by zero server-side.  Normalisation here is
  percentile-clipped (default 2nd-98th) and refuses to divide by zero.
* NDVI was inverted with ``ndvi * -1 + 1``, which maps the NDVI range [-1, 1]
  onto [0, 2] rather than [0, 1] before normalisation.  Vegetation loss is now
  computed as ``(1 - NDVI) / 2``.
* Weights are read from configuration, validated to sum to 1.0, and renormalised
  over whichever indicators are actually present -- with the active set logged,
  so a report never silently rests on fewer inputs than it claims.

Honesty note that belongs in every report using this index: the weights are
expert judgement, not fitted parameters.  Nothing in the data determines that
temperature should count for 0.20 and NO2 for 0.15.  The index is an ordinal
ranking device for comparing locations within one analysis; it is not a
measured quantity, and the sensitivity analysis exists precisely to show how
much the result moves when that judgement changes.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .satellite import _ee

logger = logging.getLogger(__name__)

#: Indicator key -> (config key, direction).  ``direction`` is +1 when a higher
#: value means more pressure and -1 when lower means more pressure.
INDICATORS = {
    "lst": "+",
    "uhi": "+",
    "ndbi": "+",
    "no2": "+",
    "co": "+",
    "aerosol": "+",
    "ndvi_loss": "+",
}

PRESSURE_CLASSES = {1: "Low", 2: "Moderate", 3: "High", 4: "Very High"}


class PressureError(RuntimeError):
    """Raised when the pressure index cannot be computed."""


class EnvironmentalPressureAnalyzer:
    """Weighted, normalised composite of environmental stress indicators."""

    def __init__(self, aoi, config):
        self.aoi = aoi
        self.config = config

    # -- weights ------------------------------------------------------------ #
    def weights(self, override: Optional[Dict[str, float]] = None) -> Dict[str, float]:
        raw = override or self.config.get("environmental_pressure.weights")
        if not raw:
            raise PressureError(
                "environmental_pressure.weights is not configured; "
                "add it to config/config.yaml or pass an explicit dict"
            )
        unknown = [k for k in raw if k not in INDICATORS]
        if unknown:
            raise PressureError(f"unknown pressure indicators: {unknown}; known: {sorted(INDICATORS)}")
        values = {k: float(v) for k, v in raw.items()}
        total = sum(values.values())
        if total <= 0:
            raise PressureError("pressure weights must sum to a positive number")
        if abs(total - 1.0) > 1e-6:
            logger.warning("pressure weights sum to %.4f; renormalising to 1.0", total)
            values = {k: v / total for k, v in values.items()}
        return values

    # -- normalisation ------------------------------------------------------ #
    def _normalize(self, image, low_pct: float = 2.0, high_pct: float = 98.0, band: str = "value"):
        """Percentile-clipped min-max normalisation to [0, 1].

        Clipping the tails stops a single hot pixel -- a burning field, a
        cloud edge, a bare rock outcrop -- from compressing the rest of the AOI
        into the bottom few percent of the scale, which plain min-max does.
        """
        ee = _ee()
        scale = int(self.config.get("processing.scale", 30))
        stats = image.reduceRegion(
            reducer=ee.Reducer.percentile([low_pct, high_pct]),
            geometry=self.aoi,
            scale=scale,
            maxPixels=int(self.config.get("processing.max_pixels", 1e9)),
        ).getInfo()

        low = stats.get(f"{band}_p{int(low_pct)}")
        high = stats.get(f"{band}_p{int(high_pct)}")
        if low is None or high is None:
            raise PressureError(f"could not compute percentiles for band {band!r}")
        low, high = float(low), float(high)
        if high - low < 1e-12:
            raise PressureError(
                f"band {band!r} has no spread between the {low_pct}th and {high_pct}th "
                f"percentiles (both {low:.6g}); it carries no information and cannot "
                "contribute to the index"
            )
        return image.subtract(low).divide(high - low).clamp(0, 1), (low, high)

    # -- index -------------------------------------------------------------- #
    def calculate(
        self,
        indicators: Dict[str, object],
        weights: Optional[Dict[str, float]] = None,
        low_pct: float = 2.0,
        high_pct: float = 98.0,
    ):
        """Return ``(pressure_index, pressure_classes, diagnostics)``.

        ``indicators`` maps indicator keys to ``ee.Image`` objects.  ``ndvi`` is
        accepted and converted to ``ndvi_loss`` internally.  Missing indicators
        are dropped and the remaining weights renormalised.
        """
        ee = _ee()
        supplied = {k: v for k, v in indicators.items() if v is not None}
        if "ndvi" in supplied and "ndvi_loss" not in supplied:
            supplied["ndvi_loss"] = supplied.pop("ndvi").multiply(-1).add(1).divide(2)
        if "ndvi_loss" in supplied:
            supplied["ndvi_loss"] = supplied["ndvi_loss"].rename("value")

        unknown = [k for k in supplied if k not in INDICATORS]
        if unknown:
            raise PressureError(f"unknown indicators: {unknown}; known: {sorted(INDICATORS)}")

        all_weights = self.weights(weights)
        active = [k for k in all_weights if k in supplied]
        if not active:
            raise PressureError(
                "none of the configured indicators were supplied; "
                f"configured {sorted(all_weights)}, supplied {sorted(supplied)}"
            )
        dropped = [k for k in all_weights if k not in supplied]
        if dropped:
            logger.warning("indicators configured but missing, renormalising: %s", dropped)

        accumulator = ee.Image.constant(0)
        weight_total = 0.0
        normalisation: Dict[str, Dict[str, float]] = {}

        for key in active:
            image = supplied[key]
            band = image.bandNames().getInfo()[0]
            normalised, (low, high) = self._normalize(
                image.select([band], ["value"]), low_pct, high_pct
            )
            if INDICATORS[key] == "-":  # pragma: no cover - all current keys are '+'
                normalised = ee.Image(1).subtract(normalised)
            weight = all_weights[key]
            accumulator = accumulator.add(normalised.multiply(weight))
            weight_total += weight
            normalisation[key] = {"weight": weight, "p_low": low, "p_high": high}
            logger.info("normalised %s over [%.6g, %.6g] at weight %.2f", key, low, high, weight)

        pressure = accumulator.divide(weight_total).multiply(100).rename("environmental_pressure")

        classes = (
            ee.Image.constant(0).toInt()
            .where(pressure.gte(75), 4)
            .where(pressure.gte(50).And(pressure.lt(75)), 3)
            .where(pressure.gte(25).And(pressure.lt(50)), 2)
            .where(pressure.gte(0).And(pressure.lt(25)), 1)
            .rename("pressure_class")
        )
        pressure = pressure.set(
            {
                "product": "environmental_pressure",
                "scale_note": "0-100 ordinal index, weights are expert judgement",
                "indicators": active,
                "weights": normalisation,
                "dropped_indicators": dropped,
            }
        )

        diagnostics = {
            "active_indicators": active,
            "dropped_indicators": dropped,
            "weight_total": weight_total,
            "normalisation": normalisation,
        }
        diagnostics.update(self._summarise(pressure, classes))
        logger.info(
            "pressure index: mean %.2f on %d indicator(s) %s",
            diagnostics["mean"], len(active), active,
        )
        return pressure, classes, diagnostics

    # -- summary ------------------------------------------------------------ #
    def _summarise(self, pressure, classes) -> Dict[str, object]:
        ee = _ee()
        scale = int(self.config.get("processing.scale", 30))
        max_pixels = int(self.config.get("processing.max_pixels", 1e9))

        raw = pressure.reduceRegion(
            reducer=ee.Reducer.mean()
            .combine(ee.Reducer.min(), "", True)
            .combine(ee.Reducer.max(), "", True)
            .combine(ee.Reducer.stdDev(), "", True)
            .combine(ee.Reducer.percentile([25, 50, 75]), "", True),
            geometry=self.aoi,
            scale=scale,
            maxPixels=max_pixels,
        ).getInfo()

        counts = (
            classes.reduceRegion(
                reducer=ee.Reducer.frequencyHistogram(),
                geometry=self.aoi,
                scale=scale,
                maxPixels=max_pixels,
            )
            .get("pressure_class")
            .getInfo()
        )
        counts = {int(k): int(v) for k, v in (counts or {}).items()}
        pixel_km2 = (scale * scale) / 1_000_000.0

        rows = []
        for code, name in PRESSURE_CLASSES.items():
            area = counts.get(code, 0) * pixel_km2
            rows.append({"code": code, "class": name, "area_km2": area})
        table = pd.DataFrame(rows)
        total = float(table["area_km2"].sum())
        table["percent"] = np.where(total > 0, table["area_km2"] / total * 100.0, 0.0)

        return {
            "mean": float(raw.get("environmental_pressure_mean", 0.0)),
            "min": float(raw.get("environmental_pressure_min", 0.0)),
            "max": float(raw.get("environmental_pressure_max", 0.0)),
            "std": float(raw.get("environmental_pressure_stdDev", 0.0)),
            "median": float(raw.get("environmental_pressure_p50", 0.0)),
            "class_table": table,
            "total_area_km2": total,
            "high_pressure_percent": float(
                table.loc[table["code"] >= 3, "percent"].sum() if len(table) else 0.0
            ),
        }

    def format_summary(self, diagnostics: Dict[str, object]) -> str:
        lines = [
            "=" * 78,
            "INTEGRATED ENVIRONMENTAL PRESSURE",
            "=" * 78,
            f"active indicators : {', '.join(diagnostics['active_indicators'])}",
        ]
        if diagnostics["dropped_indicators"]:
            lines.append(f"dropped (missing) : {', '.join(diagnostics['dropped_indicators'])}")
        lines += [
            f"weight total      : {diagnostics['weight_total']:.4f}",
            f"mean index        : {diagnostics['mean']:.2f}",
            f"median            : {diagnostics['median']:.2f}",
            f"range             : {diagnostics['min']:.2f} - {diagnostics['max']:.2f}",
            f"std deviation     : {diagnostics['std']:.2f}",
            f"high+very high    : {diagnostics['high_pressure_percent']:.2f}% of AOI",
            "-" * 78,
            diagnostics["class_table"].to_string(index=False, float_format=lambda v: f"{v:,.2f}"),
            "-" * 78,
            "NOTE: 0-100 ordinal index. Weights are expert judgement, not fitted",
            "      parameters; read the sensitivity analysis before ranking places.",
            "=" * 78,
        ]
        return "\n".join(lines)

    # -- sensitivity -------------------------------------------------------- #
    def sensitivity(self, indicators: Dict[str, object]) -> pd.DataFrame:
        """Re-run the index under alternative weightings.

        This is the part that makes the index defensible: if the ranking of
        locations flips when the weights move, the index is telling you about
        the weights rather than about the city.
        """
        schemes = {
            "configured": None,
            "equal": {k: 1.0 / len(INDICATORS) for k in INDICATORS},
            "thermal_focus": {"lst": 0.30, "uhi": 0.30, "ndbi": 0.10, "no2": 0.10,
                              "co": 0.05, "aerosol": 0.05, "ndvi_loss": 0.10},
            "air_quality_focus": {"lst": 0.10, "uhi": 0.10, "ndbi": 0.10, "no2": 0.25,
                                  "co": 0.20, "aerosol": 0.15, "ndvi_loss": 0.10},
            "vegetation_focus": {"lst": 0.10, "uhi": 0.10, "ndbi": 0.15, "no2": 0.10,
                                 "co": 0.10, "aerosol": 0.05, "ndvi_loss": 0.40},
        }

        rows: List[dict] = []
        for name, weights in schemes.items():
            try:
                _, _, diagnostics = self.calculate(indicators, weights=weights)
            except PressureError as exc:
                logger.warning("sensitivity scheme %s skipped: %s", name, exc)
                rows.append({"scheme": name, "mean": float("nan"), "median": float("nan"),
                             "high_pressure_percent": float("nan"), "note": str(exc)})
                continue
            rows.append(
                {
                    "scheme": name,
                    "mean": diagnostics["mean"],
                    "median": diagnostics["median"],
                    "std": diagnostics["std"],
                    "high_pressure_percent": diagnostics["high_pressure_percent"],
                    "note": "",
                }
            )

        frame = pd.DataFrame(rows)
        spread = float(frame["mean"].max() - frame["mean"].min())
        logger.info(
            "sensitivity: mean index ranges %.2f - %.2f (spread %.2f) across %d schemes",
            frame["mean"].min(), frame["mean"].max(), spread, len(frame),
        )
        frame.attrs["mean_spread"] = spread
        return frame
