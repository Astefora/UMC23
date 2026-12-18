"""Study area (AOI) loading and validation."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)


class AOIError(RuntimeError):
    """Raised when the study area cannot be loaded or fails validation."""


@dataclass
class AOISummary:
    path: str
    features: int
    crs: str
    area_km2: float
    bounds_lonlat: Tuple[float, float, float, float]
    centroid: Tuple[float, float]
    geometry_type: str
    warnings: List[str] = field(default_factory=list)

    def as_text(self) -> str:
        min_lon, min_lat, max_lon, max_lat = self.bounds_lonlat
        lines = [
            "=" * 78,
            "STUDY AREA",
            "=" * 78,
            f"file          : {self.path}",
            f"features      : {self.features}",
            f"geometry      : {self.geometry_type}",
            f"source CRS    : {self.crs}",
            f"area          : {self.area_km2:,.2f} km2",
            f"bounds (WGS84): lon {min_lon:.4f} .. {max_lon:.4f}, lat {min_lat:.4f} .. {max_lat:.4f}",
            f"centroid      : {self.centroid[1]:.4f} N, {self.centroid[0]:.4f} E",
        ]
        if self.warnings:
            lines.append("-" * 78)
            lines.extend(f"  ! {w}" for w in self.warnings)
        lines.append("=" * 78)
        return "\n".join(lines)


class AOIManager:
    """Load, validate and convert the study area boundary.

    Addis Ababa administrative boundaries are usually detailed multi-polygons.
    Passing the raw geometry to Earth Engine often exceeds the API's geometry
    complexity limit, so the boundary is simplified to a configurable tolerance
    before conversion and both versions are kept.
    """

    def __init__(self, path, config):
        self.path = Path(config.resolve(path))
        self.config = config
        self.gdf = None
        self.geometry_wgs84 = None
        self.ee_geometry = None
        self.summary: Optional[AOISummary] = None

    # -- loading ------------------------------------------------------------ #
    def load(self) -> "AOIManager":
        import geopandas as gpd

        if not self.path.exists():
            raise AOIError(
                f"study area file not found: {self.path}\n"
                "Expected a shapefile (.shp + .shx/.dbf/.prj) or a GeoPackage. "
                f"Set aoi.path in config/config.yaml."
            )

        gdf = gpd.read_file(self.path)
        if gdf.empty:
            raise AOIError(f"{self.path.name} contains no features")
        if gdf.geometry.isna().any():
            raise AOIError(f"{self.path.name} has {int(gdf.geometry.isna().sum())} null geometries")
        if gdf.crs is None:
            logger.warning("%s has no CRS defined; assuming WGS84", self.path.name)
            gdf = gdf.set_crs("EPSG:4326")

        invalid = int((~gdf.geometry.is_valid).sum())
        if invalid:
            logger.warning("repairing %d invalid geometries with buffer(0)", invalid)
            gdf["geometry"] = gdf.geometry.buffer(0)

        self.gdf = gdf
        logger.info("loaded %d feature(s) from %s (CRS %s)", len(gdf), self.path.name, gdf.crs)
        return self

    # -- validation --------------------------------------------------------- #
    def validate(self) -> List[str]:
        """Return validation warnings.  Raises only on hard failures."""
        if self.gdf is None:
            raise AOIError("AOI not loaded; call load() first")

        warnings: List[str] = []
        projected_crs = self.config.get("aoi.projected_crs", "EPSG:32637")
        wgs84 = self.gdf.to_crs("EPSG:4326")

        expected = self.config.get("aoi.expected_bounds", {}) or {}
        if expected:
            min_lon, min_lat, max_lon, max_lat = wgs84.total_bounds
            box = (
                float(expected.get("min_lon", -180)),
                float(expected.get("min_lat", -90)),
                float(expected.get("max_lon", 180)),
                float(expected.get("max_lat", 90)),
            )
            if not (box[0] <= min_lon and min_lat >= box[1] and max_lon <= box[2] and max_lat <= box[3]):
                warnings.append(
                    f"bounds lon {min_lon:.3f}..{max_lon:.3f}, lat {min_lat:.3f}..{max_lat:.3f} "
                    f"fall outside the expected Addis Ababa window "
                    f"lon {box[0]}..{box[2]}, lat {box[1]}..{box[3]} -- check the file"
                )

        area_km2 = self.gdf.to_crs(projected_crs).geometry.area.sum() / 1e6
        if area_km2 < 1:
            warnings.append(f"area {area_km2:.4f} km2 is implausibly small")
        if area_km2 > 5000:
            warnings.append(f"area {area_km2:.1f} km2 is larger than the Addis Ababa city region")

        if len(self.gdf) > 1:
            warnings.append(
                f"{len(self.gdf)} features will be dissolved into a single geometry"
            )

        if self.gdf.crs.to_epsg() != 4326:
            warnings.append(f"source CRS is {self.gdf.crs}, converted to EPSG:4326 for Earth Engine")

        for warning in warnings:
            logger.warning("AOI: %s", warning)
        return warnings

    # -- conversion --------------------------------------------------------- #
    def to_ee(self, simplify_m: float = 100.0, max_error_m: Optional[float] = None):
        """Build the Earth Engine geometry, dissolving and simplifying first."""
        try:
            import ee
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError("earthengine-api is not installed") from exc

        wgs84 = self.gdf.to_crs("EPSG:4326")
        if len(wgs84) > 1:
            geometry = wgs84.dissolve().geometry.iloc[0]
        else:
            geometry = wgs84.geometry.iloc[0]
        self.geometry_wgs84 = geometry

        ee_geometry = ee.Geometry(geometry.__geo_interface__, opt_geodesic=False)
        max_error = max_error_m if max_error_m is not None else max(simplify_m, 1.0)
        ee_geometry = ee_geometry.simplify(maxError=max_error)

        self.ee_geometry = ee_geometry
        logger.info(
            "Earth Engine geometry ready (simplified to %s m max error)", max_error
        )
        return ee_geometry

    # -- summary ------------------------------------------------------------ #
    def summarise(self) -> AOISummary:
        if self.gdf is None:
            raise AOIError("AOI not loaded; call load() first")
        projected_crs = self.config.get("aoi.projected_crs", "EPSG:32637")
        wgs84 = self.gdf.to_crs("EPSG:4326")
        merged = wgs84.dissolve().geometry.iloc[0] if len(wgs84) > 1 else wgs84.geometry.iloc[0]
        centroid = merged.centroid
        min_lon, min_lat, max_lon, max_lat = (float(v) for v in wgs84.total_bounds)

        self.summary = AOISummary(
            path=str(self.path),
            features=len(self.gdf),
            crs=str(self.gdf.crs),
            area_km2=float(self.gdf.to_crs(projected_crs).geometry.area.sum() / 1e6),
            bounds_lonlat=(min_lon, min_lat, max_lon, max_lat),
            centroid=(float(centroid.x), float(centroid.y)),
            geometry_type=merged.geom_type,
            warnings=self.validate(),
        )
        return self.summary

    def buffer_degrees(self, degrees: float):
        """Buffered AOI, for composites that need context beyond the boundary."""
        if self.ee_geometry is None:
            self.to_ee()
        return self.ee_geometry.buffer(degrees * 111_320)
