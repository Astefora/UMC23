"""
urban_monitoring.local_analysis
================================

Offline analysis of downloaded GeoTIFF rasters.

All heavy computation runs on local numpy/rasterio without
any Earth Engine calls. This is the module that turns downloaded
rasters into statistics, trends, change maps, and correlation tables.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

LOG = logging.getLogger(__name__)


class LocalRasterError(Exception):
    """Error reading or processing a local raster."""


def _safe_import_rasterio():
    try:
        import rasterio
        from rasterio.warp import transform_bounds
        return rasterio, transform_bounds
    except ImportError:
        raise ImportError("rasterio is required: pip install rasterio")


class RasterLoader:
    """Load and query local GeoTIFF files."""

    def __init__(self, project_root: Path) -> None:
        self.root = Path(project_root)
        self.outputs = self.root / "outputs"

    def find(self, theme: str, year: int, prefix: str) -> Optional[Path]:
        """Find a raster file by theme, year, and prefix pattern."""
        candidates = [
            self.outputs / theme / f"{prefix}_{year}.tif",
            self.outputs / theme / "landsat" / f"{prefix}_{year}.tif",
            self.outputs / theme / "sentinel2" / f"{prefix}_{year}.tif",
        ]
        for c in candidates:
            if c.exists():
                return c
        # Fallback glob
        for f in self.outputs.rglob(f"*{year}*.tif"):
            if theme in str(f.parent).lower() or prefix.lower() in f.stem.lower():
                return f
        return None

    def find_index(self, index_name: str, sensor: str, year: int) -> Optional[Path]:
        """Find a downloaded index raster."""
        return self.find(f"indices/{sensor}", year, index_name)

    def list_available(self, theme: str) -> List[int]:
        """List available years for a theme."""
        years = set()
        theme_dir = self.outputs / theme
        if theme_dir.exists():
            for f in theme_dir.rglob("*.tif"):
                for part in f.stem.split("_"):
                    if part.isdigit() and len(part) == 4:
                        years.add(int(part))
        return sorted(years)

    def read(self, path: Path) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Read raster data and profile."""
        rasterio, _ = _safe_import_rasterio()
        with rasterio.open(path) as src:
            data = src.read()
            profile = dict(src.profile)
            profile["bounds"] = src.bounds
            profile["crs"] = str(src.crs)
        return data, profile

    def read_single_band(self, path: Path) -> Tuple[np.ndarray, float]:
        """Read first band and return (2D array, nodata)."""
        rasterio, _ = _safe_import_rasterio()
        with rasterio.open(path) as src:
            data = src.read(1)
            nodata = src.nodata
        return data, nodata


class LocalStatistics:
    """Compute statistics from local rasters."""

    def __init__(self, loader: RasterLoader) -> None:
        self.loader = loader

    def basic_stats(self, data: np.ndarray,
                    nodata: Optional[float] = None) -> Dict[str, float]:
        """Mean, median, std, min, max, percentiles."""
        valid = data.copy().astype(float)
        mask = np.isfinite(valid)
        if nodata is not None:
            mask &= valid != nodata
        valid = valid[mask]

        if len(valid) == 0:
            return {"error": "no valid pixels"}

        return {
            "count": int(len(valid)),
            "mean": float(np.mean(valid)),
            "median": float(np.median(valid)),
            "std": float(np.std(valid)),
            "min": float(np.min(valid)),
            "max": float(np.max(valid)),
            "p5": float(np.percentile(valid, 5)),
            "p10": float(np.percentile(valid, 10)),
            "p25": float(np.percentile(valid, 25)),
            "p75": float(np.percentile(valid, 75)),
            "p90": float(np.percentile(valid, 90)),
            "p95": float(np.percentile(valid, 95)),
        }

    def lulc_areas(self, data: np.ndarray,
                   class_names: Dict[int, str],
                   pixel_area_m2: float = 900) -> Dict[str, Any]:
        """Compute area per LULC class."""
        px_km2 = pixel_area_m2 / 1e6
        grid = data[0] if data.ndim == 3 else data
        unique, counts = np.unique(grid[grid > 0], return_counts=True)
        class_dict = dict(zip(unique.astype(int), counts.astype(int)))
        total_km2 = sum(class_dict.values()) * px_km2

        areas = []
        for val, name in sorted(class_names.items()):
            px = class_dict.get(val, 0)
            km2 = px * px_km2
            pct = (km2 / total_km2 * 100) if total_km2 > 0 else 0
            areas.append({
                "class_value": val, "class_name": name,
                "pixels": px, "area_km2": round(km2, 3),
                "percent": round(pct, 2),
            })

        return {"classes": areas, "total_km2": round(total_km2, 2)}

    def index_stats_for_year(self, index_name: str,
                             sensor: str, year: int) -> Dict[str, Any]:
        """Load and compute stats for one index raster."""
        path = self.loader.find_index(index_name, sensor, year)
        if path is None:
            return {"index": index_name, "year": year, "error": "file not found"}
        data, nodata = self.loader.read_single_band(path)
        stats = self.basic_stats(data, nodata)
        stats.update({"index": index_name, "sensor": sensor, "year": year,
                      "path": str(path)})
        return stats


class LocalChangeDetection:
    """Change detection from local rasters."""

    def __init__(self, loader: RasterLoader) -> None:
        self.loader = loader

    def transition_matrix(
        self,
        data1: np.ndarray,
        data2: np.ndarray,
        class_names: Dict[int, str],
        pixel_area_m2: float = 900,
    ) -> Dict[str, Any]:
        """Compute transition matrix between two LULC grids."""
        g1 = data1[0] if data1.ndim == 3 else data1
        g2 = data2[0] if data2.ndim == 3 else data2

        if g1.shape != g2.shape:
            min_h = min(g1.shape[0], g2.shape[0])
            min_w = min(g1.shape[1], g2.shape[1])
            g1, g2 = g1[:min_h, :min_w], g2[:min_h, :min_w]

        px_km2 = pixel_area_m2 / 1e6
        vals = sorted(class_names.keys())
        n = len(vals)
        matrix = np.zeros((n, n))

        for i, vf in enumerate(vals):
            for j, vt in enumerate(vals):
                matrix[i, j] = ((g1 == vf) & (g2 == vt)).sum() * px_km2

        names = [class_names[v] for v in vals]

        # Change stats per class
        change_stats = []
        for i, v in enumerate(vals):
            gain = matrix[:, i].sum() - matrix[i, i]
            loss = matrix[i, :].sum() - matrix[i, i]
            change_stats.append({
                "class": class_names[v],
                "area_t1_km2": round(matrix[i, :].sum(), 2),
                "area_t2_km2": round(matrix[:, i].sum(), 2),
                "gain_km2": round(gain, 2),
                "loss_km2": round(loss, 2),
                "net_change_km2": round(gain - loss, 2),
            })

        return {
            "matrix": matrix.round(2).tolist(),
            "class_names": names,
            "class_values": vals,
            "change_stats": change_stats,
        }

    def urban_expansion(
        self,
        data1: np.ndarray,
        data2: np.ndarray,
        urban_value: int,
        pixel_area_m2: float = 900,
    ) -> Dict[str, float]:
        """Compute urban expansion metrics."""
        g1 = data1[0] if data1.ndim == 3 else data1
        g2 = data2[0] if data2.ndim == 3 else data2

        if g1.shape != g2.shape:
            min_h = min(g1.shape[0], g2.shape[0])
            min_w = min(g1.shape[1], g2.shape[1])
            g1, g2 = g1[:min_h, :min_w], g2[:min_h, :min_w]

        px_km2 = pixel_area_m2 / 1e6
        persistent = ((g1 == urban_value) & (g2 == urban_value)).sum() * px_km2
        new_urban = ((g1 != urban_value) & (g2 == urban_value)).sum() * px_km2
        lost_urban = ((g1 == urban_value) & (g2 != urban_value)).sum() * px_km2
        t1 = persistent + lost_urban
        t2 = persistent + new_urban

        return {
            "urban_t1_km2": round(t1, 2),
            "urban_t2_km2": round(t2, 2),
            "persistent_km2": round(persistent, 2),
            "new_urban_km2": round(new_urban, 2),
            "lost_urban_km2": round(lost_urban, 2),
            "net_change_km2": round(new_urban - lost_urban, 2),
            "growth_percent": round((t2 / t1 - 1) * 100, 2) if t1 > 0 else 0,
        }

    def index_change(
        self,
        path1: Path,
        path2: Path,
    ) -> Dict[str, Any]:
        """Pixel-wise change between two index rasters."""
        d1, nd1 = self.loader.read_single_band(path1)
        d2, nd2 = self.loader.read_single_band(path2)

        if d1.shape != d2.shape:
            return {"error": f"Shape mismatch: {d1.shape} vs {d2.shape}"}

        mask = np.isfinite(d1) & np.isfinite(d2)
        if nd1 is not None:
            mask &= d1 != nd1
        if nd2 is not None:
            mask &= d2 != nd2

        diff = np.where(mask, d2.astype(float) - d1.astype(float), np.nan)
        valid = diff[mask]

        if len(valid) == 0:
            return {"error": "No overlapping valid pixels"}

        return {
            "mean_change": float(np.mean(valid)),
            "median_change": float(np.median(valid)),
            "std_change": float(np.std(valid)),
            "max_increase": float(np.max(valid)),
            "max_decrease": float(np.min(valid)),
            "pct_increased": float(np.sum(valid > 0.01) / len(valid) * 100),
            "pct_decreased": float(np.sum(valid < -0.01) / len(valid) * 100),
            "pct_stable": float(np.sum(np.abs(valid) <= 0.01) / len(valid) * 100),
            "valid_pixels": int(len(valid)),
        }


class LocalTrendAnalysis:
    """Temporal trend analysis from local raster time series."""

    def __init__(self, loader: RasterLoader) -> None:
        self.loader = loader
        self.stats = LocalStatistics(loader)

    def index_trend(
        self,
        index_name: str,
        sensor: str,
        start_year: int,
        end_year: int,
    ) -> Dict[str, Any]:
        """Theil-Sen + Mann-Kendall trend for an index."""
        from scipy import stats as sp_stats

        years, means = [], []
        for year in range(start_year, end_year + 1):
            st = self.stats.index_stats_for_year(index_name, sensor, year)
            if "error" not in st:
                years.append(year)
                means.append(st["mean"])

        if len(years) < 3:
            return {"index": index_name, "n_years": len(years),
                    "error": "Need >= 3 years"}

        x = np.array(years, dtype=float)
        y = np.array(means, dtype=float)

        # Theil-Sen
        ts = sp_stats.theilslopes(y, x)
        # OLS
        ols = sp_stats.linregress(x, y)
        # Mann-Kendall
        mk = _mann_kendall(y)

        return {
            "index": index_name, "sensor": sensor,
            "years": years, "values": means, "n_years": len(years),
            "theil_sen_slope": float(ts.slope),
            "theil_sen_intercept": float(ts.intercept),
            "ols_slope": float(ols.slope),
            "ols_r_squared": float(ols.rvalue ** 2),
            "ols_p_value": float(ols.pvalue),
            "mann_kendall_tau": mk["tau"],
            "mann_kendall_p": mk["p_value"],
            "mann_kendall_trend": mk["trend"],
            "agreement": (
                "consistent"
                if ((ts.slope > 0 and ols.slope > 0 and mk["trend"] == "increasing")
                    or (ts.slope < 0 and ols.slope < 0 and mk["trend"] == "decreasing")
                    or (abs(ts.slope) < 1e-6 and mk["trend"] == "no trend"))
                else "inconsistent"
            ),
        }

    def multi_index_trends(
        self,
        sensor: str,
        start_year: int,
        end_year: int,
        indices: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Trend analysis for multiple indices."""
        if indices is None:
            # Auto-detect from available files
            avail = set()
            for year in range(start_year, end_year + 1):
                idx_dir = self.loader.outputs / "indices" / sensor / str(year)
                if idx_dir.exists():
                    for f in idx_dir.glob("*.tif"):
                        name = f.stem.rsplit("_", 1)[0]
                        avail.add(name)
            indices = sorted(avail)

        results = []
        for name in indices:
            result = self.index_trend(name, sensor, start_year, end_year)
            results.append(result)

        return results


def _mann_kendall(x: np.ndarray) -> Dict[str, Any]:
    """Mann-Kendall trend test with tie correction."""
    from scipy.stats import norm
    n = len(x)
    s = 0
    for k in range(n - 1):
        for j in range(k + 1, n):
            s += int(np.sign(x[j] - x[k]))

    unique, counts = np.unique(x, return_counts=True)
    tp = sum(t * (t - 1) * (2 * t + 5) for t in counts if t > 1)
    var_s = (n * (n - 1) * (2 * n + 5) - tp) / 18.0

    if var_s == 0:
        z = 0.0
    elif s > 0:
        z = (s - 1) / math.sqrt(var_s)
    elif s < 0:
        z = (s + 1) / math.sqrt(var_s)
    else:
        z = 0.0

    p = 2 * (1 - norm.cdf(abs(z)))
    tau = 2 * s / (n * (n - 1)) if n > 1 else 0

    if p > 0.05:
        trend = "no trend"
    elif s > 0:
        trend = "increasing"
    else:
        trend = "decreasing"

    return {"tau": float(tau), "z": float(z), "p_value": float(p), "trend": trend}