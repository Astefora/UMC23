"""Land Surface Temperature from Landsat thermal bands.

Important correction over the original notebook
-----------------------------------------------
Collection 2 Level-2 ``ST_B6`` / ``ST_B10`` is already **surface temperature**,
produced by the USGS single-channel algorithm (RIT/JPL) with ASTER GED
emissivity.  It is not top-of-atmosphere brightness temperature.  Applying a
second NDVI-threshold emissivity correction on top of it double-corrects the
product, and the original code's docstring ("the thermal band is already
calibrated to Kelvin") was only half right -- Kelvin, yes, but *surface*
temperature, not brightness temperature.

So the default path here converts ``ST`` straight to Celsius and records that
the USGS product was used.  A genuine brightness-temperature-to-LST conversion
is still provided for Level-1 inputs, where the original formula is correct:
``LST = BT / (1 + (lambda * BT / c2) * ln(eps))`` with BT in Kelvin and
c2 = 14388 um.K.  (That formula, as written in the notebook, was algebraically
fine -- verified to 0.000 K against the reference form.  The bug was feeding it
an already-corrected product, and, for Landsat 5/7, a band named ``thermal``
that actually held SWIR2 reflectance.)

Sentinel-2 has no thermal instrument, so LST and UHI are Landsat-only.  The
original notebook said this and then let the workflow pass a composite that
could contain any Landsat mission; here the sensor is carried in the product
metadata and used to pick the wavelength.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

from .satellite import _ee

logger = logging.getLogger(__name__)

#: Second radiation constant, micrometres x Kelvin.
C2_UM_K = 14388.0

#: Effective wavelength per mission, micrometres.
THERMAL_WAVELENGTH = {"L5": 11.45, "L7": 11.45, "L8": 10.90, "L9": 10.90}

#: Plausible LST range for the Addis Ababa region, degrees Celsius.
PLAUSIBLE_MIN_C = -10.0
PLAUSIBLE_MAX_C = 60.0


class LSTProcessor:
    """Derive land surface temperature from Landsat thermal data."""

    def __init__(self, aoi, config):
        self.aoi = aoi
        self.config = config

    # -- core --------------------------------------------------------------- #
    def calculate_lst(
        self,
        image,
        mission: str = "L8",
        is_surface_temperature: bool = True,
        ndvi_soil: float = 0.2,
        ndvi_veg: float = 0.5,
    ):
        """Return LST in degrees Celsius as a band named ``LST``.

        Parameters
        ----------
        is_surface_temperature:
            ``True`` (default) for Collection 2 Level-2 ``ST_B*``: the product is
            already surface temperature, so only the Kelvin -> Celsius
            conversion is applied.  ``False`` for Level-1 brightness
            temperature, where the single-channel correction is applied with an
            NDVI-threshold emissivity.
        """
        ee = _ee()
        thermal = image.select("thermal")

        if is_surface_temperature:
            lst_kelvin = thermal
            method = "USGS C02 single-channel ST product (ASTER GED emissivity)"
        else:
            lst_kelvin = self._brightness_to_surface(thermal, image, mission, ndvi_soil, ndvi_veg)
            method = f"single-channel with NDVI-threshold emissivity, lambda={THERMAL_WAVELENGTH[mission]} um"

        lst_celsius = lst_kelvin.subtract(273.15).rename("LST").set(
            {
                "product": "LST",
                "units": "Celsius",
                "mission": mission,
                "method": method,
            }
        )
        return lst_celsius

    @staticmethod
    def _brightness_to_surface(brightness, image, mission: str, ndvi_soil: float, ndvi_veg: float):
        """Single-channel correction for Level-1 brightness temperature.

        Emissivity follows the NDVI-thresholds scheme: bare soil 0.97, full
        vegetation 0.99, linear in fractional vegetation cover between the two
        NDVI bounds.  Water and dense built-up both fall below the soil bound
        and take the soil end-member, which is a known limitation of the scheme.
        """
        ee = _ee()
        ndvi = image.normalizedDifference(["nir", "red"])
        fvc = ndvi.subtract(ndvi_soil).divide(ndvi_veg - ndvi_soil).pow(2)
        fvc = fvc.clamp(0, 1)
        emissivity = fvc.multiply(0.99 - 0.97).add(0.97)

        wavelength = THERMAL_WAVELENGTH.get(mission, 10.90)
        rho = brightness.multiply(wavelength / C2_UM_K)
        return brightness.divide(ee.Image(1).add(rho.multiply(emissivity.log())))

    # -- QC ----------------------------------------------------------------- #
    def qc(self, lst, scale: Optional[int] = None) -> Dict[str, object]:
        """Sanity-check LST against a plausible range for the region.

        A composite that comes back at -100 C or +300 C means the thermal band
        was mislabelled -- exactly what the original positional band rename
        produced.  This check would have caught it.
        """
        stats = self.statistics(lst, scale=scale)
        problems = []
        mean = stats["mean"]
        if mean is None:
            problems.append("LST reduction returned no valid pixels")
        else:
            if mean < PLAUSIBLE_MIN_C or mean > PLAUSIBLE_MAX_C:
                problems.append(
                    f"mean LST {mean:.2f} C is outside the plausible range "
                    f"[{PLAUSIBLE_MIN_C}, {PLAUSIBLE_MAX_C}] for Addis Ababa"
                )
            spread = stats["max"] - stats["min"]
            if spread > 80:
                problems.append(f"LST range {spread:.1f} C is implausibly wide")
        stats["problems"] = problems
        if problems:
            logger.error("LST QC failed: %s", "; ".join(problems))
        else:
            logger.info("LST QC passed (mean %.2f C)", mean)
        return stats

    def statistics(self, lst, year: Optional[int] = None, scale: Optional[int] = None) -> Dict[str, object]:
        """Mean/min/max/std/percentiles in a single reduction."""
        ee = _ee()
        scale = scale or int(self.config.get("processing.scale", 30))
        reducer = (
            ee.Reducer.mean()
            .combine(ee.Reducer.min(), "", True)
            .combine(ee.Reducer.max(), "", True)
            .combine(ee.Reducer.stdDev(), "", True)
            .combine(ee.Reducer.percentile([5, 25, 50, 75, 95]), "", True)
        )
        raw = lst.reduceRegion(
            reducer=reducer,
            geometry=self.aoi,
            scale=scale,
            maxPixels=int(self.config.get("processing.max_pixels", 1e9)),
        ).getInfo()

        def pick(suffix: str):
            value = raw.get(f"LST_{suffix}")
            return float(value) if value is not None else None

        stats = {
            "year": year,
            "mean": pick("mean"),
            "min": pick("min"),
            "max": pick("max"),
            "std": pick("stdDev"),
            "p5": pick("p5"),
            "p25": pick("p25"),
            "median": pick("p50"),
            "p75": pick("p75"),
            "p95": pick("p95"),
            "scale": scale,
        }
        if stats["mean"] is not None:
            logger.info(
                "LST %s: mean %.2f C (median %.2f, range %.2f-%.2f)",
                year if year is not None else "", stats["mean"], stats["median"], stats["min"], stats["max"],
            )
        return stats

    def format_statistics(self, stats: Dict[str, object]) -> str:
        def fmt(value, unit="C"):
            return f"{value:>8.2f} {unit}" if value is not None else "     n/a"

        title = "LAND SURFACE TEMPERATURE"
        if stats.get("year") is not None:
            title = f"{title} - {stats['year']}"
        lines = [
            "=" * 78,
            title,
            "=" * 78,
            f"mean            : {fmt(stats['mean'])}",
            f"median          : {fmt(stats['median'])}",
            f"min / max       : {fmt(stats['min'])} / {fmt(stats['max'])}",
            f"std deviation   : {fmt(stats['std'])}",
            f"5-95 percentile : {fmt(stats['p5'])} .. {fmt(stats['p95'])}",
        ]
        if stats.get("problems"):
            lines.append("-" * 78)
            lines.append("QC PROBLEMS:")
            lines.extend(f"  ! {p}" for p in stats["problems"])
        lines.append("=" * 78)
        return "\n".join(lines)
