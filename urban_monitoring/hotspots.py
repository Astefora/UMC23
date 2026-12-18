"""
urban_monitoring.hotspots
==========================

Combined environmental hotspot analysis integrating:
- Urban Heat Island intensity (UHI)
- Land Surface Temperature (LST)
- Built-up density (NDBI / ISA)
- Air quality indicators (NO2, CO, AER_AI)
- Vegetation deficit (1 - NDVI)

Produces a 0-100 composite severity index with classified severity zones.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import ee

LOG = logging.getLogger(__name__)


class HotspotError(Exception):
    """Raised when hotspot analysis fails."""


@dataclass
class HotspotWeights:
    """Configurable weights for hotspot indicators."""
    uhi: float = 0.25
    lst: float = 0.25
    ndbi: float = 0.20
    vegetation_deficit: float = 0.15
    air_quality: float = 0.15

    def as_dict(self) -> Dict[str, float]:
        return {
            "uhi": self.uhi, "lst": self.lst, "ndbi": self.ndbi,
            "vegetation_deficit": self.vegetation_deficit,
            "air_quality": self.air_quality,
        }

    def active_sum(self, available: List[str]) -> float:
        d = self.as_dict()
        return sum(d[k] for k in available if k in d)

    def normalised(self, available: List[str]) -> Dict[str, float]:
        d = self.as_dict()
        total = self.active_sum(available)
        if total == 0:
            return {k: 0 for k in available}
        return {k: d[k] / total for k in available if k in d}


@dataclass
class HotspotSeverity:
    """Severity class definitions."""
    thresholds: List[Tuple[str, float, float, str]] = field(default_factory=lambda: [
        ("Minimal",   0,  20, "#2563EB"),
        ("Low",      20,  40, "#22C55E"),
        ("Moderate", 40,  60, "#EAB308"),
        ("High",     60,  80, "#F97316"),
        ("Critical", 80, 100, "#DC2626"),
    ])

    @property
    def names(self) -> List[str]:
        return [t[0] for t in self.thresholds]

    @property
    def colors(self) -> List[str]:
        return [t[3] for t in self.thresholds]


class HotspotAnalyzer:
    """
    Combined hotspot analysis engine.

    Parameters
    ----------
    aoi : ee.Geometry or ee.FeatureCollection
        Study area.
    config : Configuration
        Project configuration.
    weights : HotspotWeights, optional
        Custom indicator weights.
    """

    def __init__(self, aoi: Any, config: Any,
                 weights: Optional[HotspotWeights] = None) -> None:
        self.aoi = aoi
        self.config = config
        self.weights = weights or HotspotWeights()
        self.severity = HotspotSeverity()
        self._scale = config.get("processing.scale", 30) if config else 30

    def _normalise_minmax(self, image: ee.Image,
                          label: str) -> Tuple[ee.Image, Dict[str, float]]:
        """Normalise image to [0, 1] using min-max scaling within AOI."""
        stats = image.reduceRegion(
            reducer=ee.Reducer.minMax(),
            geometry=self.aoi, scale=self._scale,
            maxPixels=1e10, bestEffort=True,
        ).getInfo()
        vals = [v for v in stats.values() if v is not None]
        if len(vals) < 2:
            raise HotspotError(f"Cannot normalise {label}: no valid pixels")
        vmin, vmax = min(vals), max(vals)
        rng = vmax - vmin
        if rng < 1e-10:
            normed = image.multiply(0).rename(label)
        else:
            normed = image.subtract(vmin).divide(rng).clamp(0, 1).rename(label)
        return normed, {"min": vmin, "max": vmax}

    def compute(
        self,
        uhi: Optional[ee.Image] = None,
        lst: Optional[ee.Image] = None,
        ndbi: Optional[ee.Image] = None,
        ndvi: Optional[ee.Image] = None,
        air_quality: Optional[ee.Image] = None,
    ) -> Tuple[ee.Image, ee.Image, Dict[str, Any]]:
        """
        Compute combined hotspot raster.

        Returns
        -------
        (intensity, severity, diagnostics)
            intensity : ee.Image, 0-100 continuous
            severity  : ee.Image, 1-5 classified
            diagnostics : dict with stats and weights
        """
        indicators: Dict[str, ee.Image] = {}
        stats: Dict[str, Dict[str, float]] = {}

        if uhi is not None:
            n, s = self._normalise_minmax(uhi.select(0), "uhi")
            indicators["uhi"] = n
            stats["uhi"] = s

        if lst is not None:
            n, s = self._normalise_minmax(lst.select(0), "lst")
            indicators["lst"] = n
            stats["lst"] = s

        if ndbi is not None:
            n, s = self._normalise_minmax(ndbi.select(0), "ndbi")
            indicators["ndbi"] = n
            stats["ndbi"] = s

        if ndvi is not None:
            # Vegetation deficit = 1 - NDVI
            deficit = ndvi.select(0).multiply(-1).add(1).rename("vegetation_deficit")
            n, s = self._normalise_minmax(deficit, "vegetation_deficit")
            indicators["vegetation_deficit"] = n
            stats["vegetation_deficit"] = s

        if air_quality is not None:
            n, s = self._normalise_minmax(air_quality.select(0), "air_quality")
            indicators["air_quality"] = n
            stats["air_quality"] = s

        if not indicators:
            raise HotspotError("No valid indicators provided")

        # Weighted sum
        available = list(indicators.keys())
        norm_weights = self.weights.normalised(available)

        composite = None
        for key, normed in indicators.items():
            w = norm_weights.get(key, 0)
            weighted = normed.multiply(w)
            composite = weighted if composite is None else composite.add(weighted)

        intensity = composite.multiply(100).clamp(0, 100).rename("hotspot_intensity")
        intensity = intensity.clip(self.aoi)

        # Classify severity
        severity = ee.Image(0).rename("hotspot_severity")
        for i, (name, lo, hi, _) in enumerate(self.severity.thresholds, 1):
            severity = severity.where(
                intensity.gte(lo).And(intensity.lt(hi)), i
            )
        severity = severity.clip(self.aoi).toInt()

        # Overall stats
        overall = intensity.reduceRegion(
            reducer=(ee.Reducer.mean()
                     .combine(ee.Reducer.stdDev(), sharedInputs=True)
                     .combine(ee.Reducer.percentile([10, 25, 50, 75, 90]),
                              sharedInputs=True)),
            geometry=self.aoi, scale=self._scale,
            maxPixels=1e10, bestEffort=True,
        ).getInfo()

        # Severity area breakdown
        severity_areas = self._severity_areas(severity)

        diagnostics = {
            "n_indicators": len(indicators),
            "indicators_used": available,
            "weights_raw": self.weights.as_dict(),
            "weights_normalised": norm_weights,
            "indicator_stats": stats,
            "hotspot_stats": overall,
            "severity_areas_km2": severity_areas,
            "severity_classes": self.severity.names,
        }

        LOG.info("Hotspot analysis: %d indicators, mean intensity %.1f",
                 len(indicators), overall.get("hotspot_intensity_mean", 0) or 0)

        return intensity, severity, diagnostics

    def _severity_areas(self, severity: ee.Image) -> Dict[str, float]:
        """Area in km² per severity class."""
        areas = {}
        pixel_area = ee.Image.pixelArea().divide(1e6)
        for i, (name, _, _, _) in enumerate(self.severity.thresholds, 1):
            mask = severity.eq(i)
            area = pixel_area.updateMask(mask).reduceRegion(
                reducer=ee.Reducer.sum(),
                geometry=self.aoi, scale=self._scale,
                maxPixels=1e10, bestEffort=True,
            ).getInfo()
            val = list(area.values())[0] if area else 0
            areas[name] = float(val) if val else 0.0
        return areas

    def temporal_hotspots(
        self,
        yearly_data: Dict[int, Dict[str, ee.Image]],
    ) -> Dict[int, Tuple[ee.Image, ee.Image, Dict[str, Any]]]:
        """
        Compute hotspots for every year.

        Parameters
        ----------
        yearly_data : {year: {indicator_name: ee.Image}}

        Returns
        -------
        {year: (intensity, severity, diagnostics)}
        """
        results = {}
        for year in sorted(yearly_data):
            data = yearly_data[year]
            try:
                intensity, severity, diag = self.compute(
                    uhi=data.get("uhi"),
                    lst=data.get("lst"),
                    ndbi=data.get("ndbi"),
                    ndvi=data.get("ndvi"),
                    air_quality=data.get("air_quality"),
                )
                diag["year"] = year
                results[year] = (intensity, severity, diag)
                LOG.info("Hotspots %d: mean=%.1f", year,
                         diag["hotspot_stats"].get("hotspot_intensity_mean", 0) or 0)
            except HotspotError as exc:
                LOG.warning("Hotspots %d: %s", year, exc)
        return results

    def format_diagnostics(self, diag: Dict[str, Any]) -> str:
        """Format diagnostics as text."""
        lines = ["Combined Hotspot Analysis", "=" * 40]
        lines.append(f"Indicators: {', '.join(diag['indicators_used'])}")
        lines.append(f"Weights: {diag['weights_normalised']}")
        hs = diag.get("hotspot_stats", {})
        lines.append(f"Mean intensity: {hs.get('hotspot_intensity_mean', 0):.1f}")
        lines.append(f"Std: {hs.get('hotspot_intensity_stdDev', 0):.1f}")
        lines.append("\nSeverity breakdown (km²):")
        for name, area in diag.get("severity_areas_km2", {}).items():
            lines.append(f"  {name:<12} {area:>8.1f}")
        return "\n".join(lines)