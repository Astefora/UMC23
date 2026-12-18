"""Urban Heat Island analysis.

Two corrections over the original notebook
------------------------------------------
1. ``identify_hotspots(method='getis_ord')`` was **not** Getis-Ord Gi*.  It
   computed a local z-score against a circular kernel mean/std, with no global
   mean or variance, no boundary weighting and no false-discovery-rate
   control.  The method is kept because it is useful and cheap, but it is now
   named ``local_zscore`` and documented as what it actually is.  Labelling a
   local z-score "Gi* significant at 95%" in a report would be a false claim.

2. The urban-rural difference silently returned an image built on ``None`` when
   either mask was empty.  Here an empty mask raises :class:`UHIError` with a
   message that says which class had no pixels.

UHI needs LULC (to define urban and rural) and LST (Landsat only -- Sentinel-2
has no thermal instrument).
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

from .satellite import _ee

logger = logging.getLogger(__name__)

HOTSPOT_METHODS = ("local_zscore", "upper_quantile")


class UHIError(RuntimeError):
    """Raised when UHI cannot be computed from the supplied inputs."""


class UHIAnalyzer:
    """Urban Heat Island intensity and hotspot mapping."""

    def __init__(self, aoi, config):
        self.aoi = aoi
        self.config = config

    # -- masks -------------------------------------------------------------- #
    def _class_mask(self, lulc, values: List[int]):
        ee = _ee()
        mask = lulc.eq(values[0])
        for value in values[1:]:
            mask = mask.Or(lulc.eq(value))
        return mask

    def _mean_temperature(self, lst, mask) -> Optional[float]:
        ee = _ee()
        scale = int(self.config.get("processing.scale", 30))
        value = (
            lst.updateMask(mask)
            .reduceRegion(
                reducer=ee.Reducer.mean(),
                geometry=self.aoi,
                scale=scale,
                maxPixels=int(self.config.get("processing.max_pixels", 1e9)),
            )
            .get("LST")
            .getInfo()
        )
        return float(value) if value is not None else None

    # -- intensity ---------------------------------------------------------- #
    def calculate_uhi(
        self,
        lst,
        lulc,
        method: str = "urban_rural_difference",
    ) -> Tuple[object, Dict[str, object]]:
        """Return ``(uhi_raster, diagnostics)``.

        Methods
        -------
        ``urban_rural_difference``
            Pixel LST minus the AOI-wide mean rural LST.  ``diagnostics``
            carries the urban and rural means and the scalar UHI intensity
            (their difference), which is the value to quote in a report.
        ``normalised_anomaly``
            ``(LST - mean) / std`` over the whole AOI.  Dimensionless, so it is
            comparable across dates without needing a rural reference.
        ``threshold``
            LST minus the 75th percentile; positive values are the warmest
            quarter of the AOI.
        """
        ee = _ee()
        scale = int(self.config.get("processing.scale", 30))
        urban_class = int(self.config.urban_class_value)
        rural_values = self.config.rural_class_values

        if method == "urban_rural_difference":
            urban_mask = self._class_mask(lulc, [urban_class])
            rural_mask = self._class_mask(lulc, rural_values)

            urban_mean = self._mean_temperature(lst, urban_mask)
            rural_mean = self._mean_temperature(lst, rural_mask)
            if urban_mean is None:
                raise UHIError(
                    f"no pixels of class {urban_class} "
                    f"({self.config.lulc_classes[urban_class].name}) inside the AOI "
                    "for this date; cannot compute the urban-rural difference"
                )
            if rural_mean is None:
                raise UHIError(
                    f"no pixels of the rural reference classes {rural_values} inside "
                    "the AOI for this date. Either the AOI is fully built up, or the "
                    "LULC classification is wrong -- check the class areas first."
                )

            raster = lst.subtract(rural_mean).rename("UHI").set(
                {
                    "product": "UHI",
                    "method": method,
                    "units": "Celsius",
                    "urban_class": urban_class,
                    "rural_classes": rural_values,
                    "urban_mean_c": urban_mean,
                    "rural_mean_c": rural_mean,
                    "uhi_intensity_c": urban_mean - rural_mean,
                }
            )
            diagnostics = {
                "method": method,
                "urban_mean_c": urban_mean,
                "rural_mean_c": rural_mean,
                "uhi_intensity_c": urban_mean - rural_mean,
                "urban_class": urban_class,
                "rural_classes": rural_values,
            }
            logger.info(
                "UHI intensity %+.2f C (urban %.2f, rural %.2f)",
                urban_mean - rural_mean, urban_mean, rural_mean,
            )
            return raster, diagnostics

        if method == "normalised_anomaly":
            stats = lst.reduceRegion(
                reducer=ee.Reducer.mean().combine(ee.Reducer.stdDev(), "", True),
                geometry=self.aoi,
                scale=scale,
                maxPixels=int(self.config.get("processing.max_pixels", 1e9)),
            ).getInfo()
            mean, std = stats.get("LST_mean"), stats.get("LST_stdDev")
            if not mean or not std:
                raise UHIError("LST has no variance inside the AOI; cannot normalise")
            raster = lst.subtract(mean).divide(std).rename("UHI").set(
                {"product": "UHI", "method": method, "units": "standard deviations",
                 "lst_mean_c": mean, "lst_std_c": std}
            )
            return raster, {"method": method, "lst_mean_c": mean, "lst_std_c": std}

        if method == "threshold":
            percentile = 75
            value = (
                lst.reduceRegion(
                    reducer=ee.Reducer.percentile([percentile]),
                    geometry=self.aoi,
                    scale=scale,
                    maxPixels=int(self.config.get("processing.max_pixels", 1e9)),
                )
                .get("LST_p75")
                .getInfo()
            )
            if value is None:
                raise UHIError("LST percentile reduction returned no value")
            raster = lst.subtract(value).rename("UHI").set(
                {"product": "UHI", "method": method, "units": "Celsius",
                 "threshold_percentile": percentile, "threshold_c": value}
            )
            return raster, {"method": method, "threshold_c": value, "threshold_percentile": percentile}

        raise UHIError(
            f"unknown UHI method {method!r}; use 'urban_rural_difference', "
            "'normalised_anomaly' or 'threshold'"
        )

    # -- hotspots ----------------------------------------------------------- #
    def hotspots(
        self,
        uhi,
        method: str = "local_zscore",
        radius_m: int = 1000,
        min_std: float = 0.25,
        z_threshold: float = 1.96,
        quantile: int = 90,
        analysis_scale: Optional[int] = None,
        tile_scale: Optional[int] = None,
    ):
        """Hotspot / coldspot classification.

        ``local_zscore``
            ``(x - neighbourhood mean) / neighbourhood std`` over a circular
            kernel of ``radius_m`` metres.  Values above ``z_threshold`` are
            hotspots, below ``-z_threshold`` coldspots.  The AOI is buffered
            inward by the radius first, because edge pixels otherwise see a
            truncated neighbourhood and get inflated z-scores.  **This is not
            Getis-Ord Gi***: it uses local rather than global statistics and
            applies no FDR correction, so the z-threshold should be read as a
            relative ranking, not a significance test.

            The neighbourhood statistics are computed at ``analysis_scale``
            (default 120 m) rather than the 30 m processing grid.  Landsat
            thermal bands are natively 60-120 m, so the finer grid only adds
            computation without adding information.

        ``upper_quantile``
            Simple threshold on the ``quantile``-th percentile of UHI.  Cheap,
            transparent, and the right default when you need a defensible
            statement rather than a spatial statistic.

        Output raster: 1 = hotspot, -1 = coldspot (``local_zscore`` only),
        0 = neither.
        """
        ee = _ee()

        if method not in HOTSPOT_METHODS:
            raise UHIError(
                f"unknown hotspot method {method!r}; choose from {HOTSPOT_METHODS}"
            )

        analysis_scale = int(
            analysis_scale
            or self.config.get("analysis.uhi_hotspot_scale", 120)
        )
        tile_scale = int(
            tile_scale
            or self.config.get("analysis.uhi_hotspot_tile_scale", 8)
        )

        # Use one well-defined band name throughout the calculation.
        source = uhi.select("UHI").clip(self.aoi)

        if method == "local_zscore":
            # Resample to a coarser thermal analysis resolution to prevent
            # the neighbourhood convolution from timing out.
            projection = source.projection()
            work = (
                source
                .resample("bilinear")
                .reproject(crs=projection, scale=analysis_scale)
            )

            kernel = ee.Kernel.circle(
                radius=radius_m,
                units="meters",
                normalize=False,
            )

            # Calculate mean and standard deviation in a single neighbourhood
            # pass to halve the number of expensive focal operations.
            neighborhood_reducer = ee.Reducer.mean().combine(
                ee.Reducer.stdDev(),
                "",
                True,
            )

            neighborhood = work.reduceNeighborhood(
                reducer=neighborhood_reducer,
                kernel=kernel,
                skipMasked=True,
            )

            local_mean = neighborhood.select("UHI_mean")
            local_std = neighborhood.select("UHI_stdDev").max(min_std)

            z = (
                work.subtract(local_mean)
                .divide(local_std)
                .rename("local_zscore")
            )

            # Avoid edge-biased statistics caused by truncated neighbourhoods.
            interior = self.aoi.buffer(-radius_m)

            raster = (
                ee.Image.constant(0)
                .toInt()
                .rename("hotspots")
                .where(z.gt(z_threshold), 1)
                .where(z.lt(-z_threshold), -1)
                .updateMask(work.mask())
                .clip(interior)
                .set(
                    {
                        "product": "UHI_hotspots",
                        "method": method,
                        "radius_m": radius_m,
                        "z_threshold": z_threshold,
                        "analysis_scale": analysis_scale,
                        "note": (
                            "Local z-score, not Getis-Ord Gi*; "
                            "no FDR correction"
                        ),
                    }
                )
            )

            logger.info(
                "hotspots: local z-score, radius %d m, |z| > %.2f, "
                "analysis scale %d m",
                radius_m, z_threshold, analysis_scale,
            )
            return raster

        # -- upper_quantile ------------------------------------------------- #
        percentile_result = source.reduceRegion(
            reducer=ee.Reducer.percentile([quantile]),
            geometry=self.aoi,
            scale=analysis_scale,
            maxPixels=int(self.config.get("processing.max_pixels", 1e9)),
            tileScale=tile_scale,
        )

        value = percentile_result.get("UHI_p" + str(quantile)).getInfo()

        if value is None:
            raise UHIError("UHI percentile reduction returned no value")

        raster = (
            ee.Image.constant(0)
            .toInt()
            .rename("hotspots")
            .where(source.gt(value), 1)
            .updateMask(source.mask())
            .clip(self.aoi)
            .set(
                {
                    "product": "UHI_hotspots",
                    "method": method,
                    "quantile": quantile,
                    "threshold": value,
                    "analysis_scale": analysis_scale,
                }
            )
        )

        logger.info(
            "hotspots: upper %d%% of UHI, threshold %.3f, analysis scale %d m",
            quantile, value, analysis_scale,
        )
        return raster

    def hotspot_areas(
        self,
        hotspots,
        scale: Optional[int] = None,
        tile_scale: Optional[int] = None,
    ) -> Dict[str, float]:
        """Area of hotspot / neutral / coldspot in one reduction.

        Uses ``tileScale`` to split the reduction across multiple workers and
        avoid the 5-minute interactive computation timeout.
        """
        ee = _ee()

        scale = int(
            scale
            or self.config.get("analysis.uhi_hotspot_scale", 120)
        )
        tile_scale = int(
            tile_scale
            or self.config.get("analysis.uhi_hotspot_tile_scale", 8)
        )

        counts = (
            hotspots.reduceRegion(
                reducer=ee.Reducer.frequencyHistogram(),
                geometry=self.aoi,
                scale=scale,
                maxPixels=int(self.config.get("processing.max_pixels", 1e9)),
                tileScale=tile_scale,
            )
            .get("hotspots")
            .getInfo()
        )
        counts = {int(float(k)): int(v) for k, v in (counts or {}).items()}
        pixel_km2 = (scale * scale) / 1_000_000.0

        out = {
            "hotspot_km2": counts.get(1, 0) * pixel_km2,
            "neutral_km2": counts.get(0, 0) * pixel_km2,
            "coldspot_km2": counts.get(-1, 0) * pixel_km2,
        }
        total = sum(out.values())
        out["total_km2"] = total
        out["hotspot_percent"] = (
            out["hotspot_km2"] / total * 100.0 if total > 0 else 0.0
        )
        out["coldspot_percent"] = (
            out["coldspot_km2"] / total * 100.0 if total > 0 else 0.0
        )
        out["scale"] = scale

        logger.info(
            "hotspot area %.2f km2 (%.1f%%), coldspot %.2f km2 (scale %d m)",
            out["hotspot_km2"], out["hotspot_percent"],
            out["coldspot_km2"], scale,
        )
        return out