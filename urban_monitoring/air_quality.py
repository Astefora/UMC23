"""Air quality from Sentinel-5P TROPOMI.

Corrections over the original notebook
--------------------------------------
* Reductions used ``scale=1000`` for every product.  TROPOMI NRTI L3 pixels are
  ~3.5 x 7 km, so a 1000 m ``reduceRegion`` oversamples by roughly an order of
  magnitude in area and the resulting statistics are dominated by resampling
  rather than by the atmosphere.  Each product now reduces at its own native
  scale, taken from the sensor registry.
* No ``qa_value`` filter.  NRTI scenes carry a per-pixel quality flag; composites
  built without filtering it mix retrievals the product itself flags as poor.
  The collection builder filters ``qa_value >= min_qa`` by default.

Standing caveat, restated in every product's metadata and in the reports: these
are **vertical column** amounts from a sun-synchronous nadir sounder.  They are
not ground-level concentrations and must not be read as exposure.  A high NO2
column over Addis Ababa indicates more NO2 in the atmospheric column above the
city, which correlates with emissions but is also modulated by boundary-layer
height, chemistry and cloud contamination.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import pandas as pd

from .satellite import _ee
from .sensors import AIR_QUALITY

logger = logging.getLogger(__name__)

PRODUCTS = tuple(AIR_QUALITY.keys())


class AirQualityProcessor:
    """Composite and summarise Sentinel-5P column products."""

    def __init__(self, aoi, config):
        self.aoi = aoi
        self.config = config

    # -- composites --------------------------------------------------------- #
    def composite(
        self,
        product: str,
        start: str,
        end: str,
        reducer: str = "median",
        min_qa: float = 0.5,
    ):
        """Temporal composite of one column product.

        ``median`` is the default: TROPOMI NRTI retrievals have occasional
        outliers, and a mean composite is pulled around by them.
        """
        from .satellite import SatelliteProcessor

        if product not in AIR_QUALITY:
            raise KeyError(f"unknown air quality product {product!r}; choose from {PRODUCTS}")

        ee = _ee()
        collection = SatelliteProcessor(self.aoi, self.config).air_quality_collection(
            product, start, end, min_qa=min_qa
        )
        count = collection.size().getInfo()
        spec = AIR_QUALITY[product]
        if not count:
            logger.warning(
                "%s: no scenes with qa_value >= %s in %s .. %s", product, min_qa, start, end
            )
            return None

        if reducer not in ("median", "mean", "min", "max"):
            raise ValueError(f"unsupported reducer {reducer!r}")
        image = getattr(collection, reducer)().rename(product).set(
            {
                "product": product,
                "start_date": start,
                "end_date": end,
                "reducer": reducer,
                "n_images": count,
                "min_qa": min_qa,
                "units": spec["units"],
                "native_scale_m": spec["scale"],
                "description": spec["description"],
                "caveat": "vertical column amount, not ground-level concentration",
            }
        )
        logger.info("%s composite: %d scene(s), %s reducer", product, count, reducer)
        return image

    # -- statistics --------------------------------------------------------- #
    def statistics(self, image, product: str) -> Dict[str, object]:
        """Summary statistics reduced at the product's native scale."""
        ee = _ee()
        spec = AIR_QUALITY[product]
        scale = int(spec["scale"])
        reducer = (
            ee.Reducer.mean()
            .combine(ee.Reducer.min(), "", True)
            .combine(ee.Reducer.max(), "", True)
            .combine(ee.Reducer.stdDev(), "", True)
            .combine(ee.Reducer.percentile([25, 50, 75, 90]), "", True)
        )
        raw = image.reduceRegion(
            reducer=reducer,
            geometry=self.aoi,
            scale=scale,
            maxPixels=int(self.config.get("processing.max_pixels", 1e9)),
        ).getInfo()

        def pick(suffix: str) -> Optional[float]:
            value = raw.get(f"{product}_{suffix}")
            return float(value) if value is not None else None

        stats = {
            "product": product,
            "units": spec["units"],
            "native_scale_m": scale,
            "mean": pick("mean"),
            "min": pick("min"),
            "max": pick("max"),
            "std": pick("stdDev"),
            "p25": pick("p25"),
            "median": pick("p50"),
            "p75": pick("p75"),
            "p90": pick("p90"),
            "description": spec["description"],
            "caveat": "vertical column amount, not ground-level concentration",
        }
        if stats["mean"] is not None:
            logger.info(
                "%s mean %.4e %s (median %.4e, p90 %.4e) at %d m",
                product, stats["mean"], spec["units"], stats["median"], stats["p90"], scale,
            )
        return stats

    def format_statistics(self, stats: Dict[str, object]) -> str:
        def fmt(value):
            return f"{value:.4e}" if value is not None else "     n/a"

        lines = [
            "=" * 78,
            f"AIR QUALITY - {stats['product']}",
            "=" * 78,
            f"description     : {stats['description']}",
            f"units           : {stats['units']}",
            f"native scale    : {stats['native_scale_m']} m",
            f"mean            : {fmt(stats['mean'])}",
            f"median          : {fmt(stats['median'])}",
            f"min / max       : {fmt(stats['min'])} / {fmt(stats['max'])}",
            f"std deviation   : {fmt(stats['std'])}",
            f"75th / 90th %ile: {fmt(stats['p75'])} / {fmt(stats['p90'])}",
            "-" * 78,
            f"NOTE: {stats['caveat']}",
            "=" * 78,
        ]
        return "\n".join(lines)

    # -- hotspots ----------------------------------------------------------- #
    def hotspots(self, image, product: str, quantile: int = 90):
        """Binary hotspot mask above a percentile of the composite."""
        ee = _ee()
        spec = AIR_QUALITY[product]
        value = (
            image.reduceRegion(
                reducer=ee.Reducer.percentile([quantile]),
                geometry=self.aoi,
                scale=int(spec["scale"]),
                maxPixels=int(self.config.get("processing.max_pixels", 1e9)),
            )
            .get(f"{product}_p{quantile}")
            .getInfo()
        )
        if value is None:
            logger.warning("%s: percentile reduction returned no value", product)
            return None
        raster = (
            image.gt(value).toInt().rename(f"{product.lower()}_hotspot").set(
                {
                    "product": f"{product}_hotspot",
                    "quantile": quantile,
                    "threshold": value,
                    "native_scale_m": spec["scale"],
                    "caveat": "relative column-density ranking, not exposure",
                }
            )
        )
        logger.info("%s hotspots: above p%d (%.4e)", product, quantile, value)
        return raster

    # -- time series -------------------------------------------------------- #
    def monthly_series(self, product: str, start: str, end: str, min_qa: float = 0.5) -> pd.DataFrame:
        """One row per month with the AOI mean column amount."""
        ee = _ee()
        from .satellite import SatelliteProcessor

        spec = AIR_QUALITY[product]
        collection = SatelliteProcessor(self.aoi, self.config).air_quality_collection(
            product, start, end, min_qa=min_qa
        )
        rows: List[dict] = []
        collection = collection.map(
            lambda img: img.set(
                "month",
                ee.Date(img.get("system:time_start")).format("YYYY-MM"),
            )
        )
        grouped = collection.reduceColumns(
            reducer=ee.Reducer.mean().group(groupField="month"),
            selectors=["value", "month"],
        ).getInfo()

        for entry in grouped.get("groups", []):
            mean = entry.get("mean")
            if mean is None:
                continue
            rows.append({"month": entry.get("group"), "mean": float(mean)})

        frame = pd.DataFrame(rows).sort_values("month").reset_index(drop=True)
        frame["product"] = product
        frame["units"] = spec["units"]
        logger.info("%s monthly series: %d month(s)", product, len(frame))
        return frame
