import json
import math
import random
import base64
import os
from importlib.util import find_spec
from pathlib import Path

_rasterio_spec = find_spec("rasterio")
if _rasterio_spec and _rasterio_spec.origin:
    _rasterio_data_dir = Path(_rasterio_spec.origin).parent
    _bundled_proj_dir = _rasterio_data_dir / "proj_data"
    if (_bundled_proj_dir / "proj.db").exists():
        os.environ["PROJ_LIB"] = str(_bundled_proj_dir)
        os.environ["PROJ_DATA"] = str(_bundled_proj_dir)
        os.environ["GDAL_DATA"] = str(_rasterio_data_dir / "gdal_data")

from django.conf import settings
from django.http import JsonResponse, HttpResponse
from io import BytesIO
import numpy as np
from PIL import Image
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine, array_bounds
from rasterio.warp import calculate_default_transform, reproject
from django.shortcuts import render
from django.views.decorators.http import require_GET

from urban_dashboard_app.csv_loader import (
    get_csv_trend,
    get_csv_seasonal,
    get_csv_statistics,
    get_csv_points,
)
from urban_dashboard_app.hotspot_raster_loader import (
    get_hotspot_points_from_raster,
    get_hotspot_raster_summary,
    read_hotspot_raster,
)


DATASET_FILES = {
    "lst_annual": "outputs/data/lst_stats_annual.json",
    "lst_monthly": "outputs/data/lst_stats_monthly.json",
    "lst_seasonal": "outputs/data/lst_stats_seasonal.json",
    "correlations": "outputs/data/correlations.json",
    "accuracy": "outputs/data/accuracy_landsat.json",
    "realtime": "outputs/data/realtime_state.json",
    "realtime_availability": "outputs/data/realtime_availability.json",
    "hotspots": "outputs/data/hotspot_diagnostics.json",
    "index_trends": "outputs/data/index_trends.json",
    "lulc_landsat": "outputs/data/lulc_areas_landsat.json",
    "lulc_sentinel2": "outputs/data/lulc_areas_sentinel2.json",
    "uhi_annual": "outputs/data/uhi_diag_annual.json",
    "uhi_monthly": "outputs/data/uhi_diag_monthly.json",
    "uhi_seasonal": "outputs/data/uhi_diag_seasonal.json",
}

LULC_CLASS_COLORS = {
    1: (239, 68, 68),
    2: (22, 101, 52),
    3: (234, 179, 8),
    4: (132, 204, 22),
    5: (210, 180, 140),
    6: (37, 99, 235),
}


def _limit_raster_dimensions(transform, width, height, max_dimension=800):
    factor = max(width, height) / max_dimension
    if factor <= 1:
        return transform, width, height
    return (
        transform * Affine.scale(factor, factor),
        max(1, round(width / factor)),
        max(1, round(height / factor)),
    )

# ---------- Air Quality config ----------
POLLUTANT_META = {
    "NO2":   {"unit": "ppb",     "max": 50,   "palette": ["#22c55e", "#eab308", "#f97316", "#dc2626"]},
    "SO2":   {"unit": "ppb",     "max": 75,   "palette": ["#22c55e", "#eab308", "#f97316", "#dc2626"]},
    "PM2.5": {"unit": "µg/m³",   "max": 150,  "palette": ["#22c55e", "#eab308", "#f97316", "#dc2626"]},
    "O3":    {"unit": "mol/m²",  "max": 0.2,  "palette": ["#22c55e", "#eab308", "#f97316", "#dc2626"]},
    "CO":    {"unit": "mol/m²",  "max": 0.05, "palette": ["#22c55e", "#eab308", "#f97316", "#dc2626"]},
    "PM10":  {"unit": "µg/m³",   "max": 250,  "palette": ["#22c55e", "#eab308", "#f97316", "#dc2626"]},
}
SEASONS = ["Winter", "Spring", "Summer", "Autumn"]
DATA_SOURCES = [
    "Satellite estimates",
    "Ground observations",
    "Pollution episodes",
]
AQ_CENTER = (9.03, 38.74)   # Addis Ababa


def _safe_file_list(base_dir: Path, limit: int = 20):
    if not base_dir.exists():
        return []
    items = []
    for path in base_dir.rglob("*"):
        try:
            items.append(str(path.relative_to(base_dir.parent)))
        except ValueError:
            items.append(str(path.name))
        if len(items) >= limit:
            break
    return sorted(items)


def _load_json_file(relative_path: str):
    file_path = Path(settings.BASE_DIR) / relative_path
    if not file_path.exists():
        return None
    try:
        return json.loads(file_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def _build_dashboard_summary():
    summary = {
        "study_area_km2": 546.25,
        "latest_year": 2026,
        "lst_mean_c": 28.45,
        "builtup_area_km2": 268.4,
        "builtup_percent": 49.1,
        "uhi_intensity_c": 3.42,
        "urban_mean_c": 29.85,
        "rural_mean_c": 26.43,
        "correlation_label": "N/A",
        "hotspot_coverage_km2": None,
    }

    lst_data = _load_json_file("outputs/data/lst_stats_annual.json") or {}
    if isinstance(lst_data, dict) and lst_data:
        years = sorted(int(y) for y in lst_data if str(y).isdigit())
        if years:
            summary["latest_year"] = years[-1]
            latest = lst_data.get(str(years[-1]), {})
            if isinstance(latest, dict):
                summary["lst_mean_c"] = latest.get("mean", 28.45)
                summary["study_area_km2"] = float(latest.get("area_km2", 546.25) or 546.25)

    lulc_data = _load_json_file("outputs/data/lulc_areas_landsat.json") or {}
    if isinstance(lulc_data, dict) and lulc_data:
        years = sorted(int(y) for y in lulc_data if str(y).isdigit())
        if years:
            latest_lulc = lulc_data.get(str(years[-1]), {})
            areas = latest_lulc.get("areas_km2", {})
            pcts = latest_lulc.get("percentages", {})
            if "Built-up" in areas:
                summary["builtup_area_km2"] = float(areas["Built-up"])
            if "Built-up" in pcts:
                summary["builtup_percent"] = float(pcts["Built-up"])

    uhi_data = _load_json_file("outputs/data/uhi_diag_annual.json") or {}
    if isinstance(uhi_data, dict) and uhi_data:
        years = sorted(int(y) for y in uhi_data if str(y).isdigit())
        if years:
            latest_uhi = uhi_data.get(str(years[-1]), {})
            summary["uhi_intensity_c"] = latest_uhi.get("uhi_intensity_c", 3.42)
            summary["urban_mean_c"] = latest_uhi.get("urban_mean_c", 29.85)
            summary["rural_mean_c"] = latest_uhi.get("rural_mean_c", 26.43)

    corr_data = _load_json_file("outputs/data/correlations.json") or []
    if corr_data:
        best = max(corr_data, key=lambda item: abs(float(item.get("r", 0) or 0.0)))
        summary["correlation_label"] = f"{best.get('label_a')} vs {best.get('label_b')}"

    hotspot_data = _load_json_file("outputs/data/hotspot_diagnostics.json") or {}
    if isinstance(hotspot_data, dict):
        years = sorted(int(y) for y in hotspot_data if str(y).isdigit())
        if years:
            latest = hotspot_data.get(str(years[-1]), {})
            severity = latest.get("severity_areas_km2", {})
            if isinstance(severity, dict):
                summary["hotspot_coverage_km2"] = sum(float(v) for v in severity.values())

    return summary


# ---------- Air Quality helpers ----------
def _aq_seed(pollutant: str, year: int, season: str) -> int:
    return ord(pollutant[0]) * 31 + year * 7 + SEASONS.index(season) * 13


def build_heat_data(pollutant: str, year: int, season: str, n: int = 400):
    """Deterministic pseudo-random heatmap points around Addis Ababa."""
    rng = random.Random(_aq_seed(pollutant, year, season))
    points = []
    for _ in range(n):
        r = (rng.random() ** 1.6) * 0.35
        theta = rng.random() * math.pi * 2
        lat = AQ_CENTER[0] + math.cos(theta) * r * (0.7 + rng.random() * 0.6)
        lng = AQ_CENTER[1] + math.sin(theta) * r
        intensity = max(0.0, 1 - r / 0.4) * (0.5 + rng.random() * 0.5)
        points.append([lat, lng, intensity])
    return points


def compute_stats(pollutant: str, points) -> dict:
    pmax = POLLUTANT_META[pollutant]["max"]
    values = [p[2] * pmax for p in points]
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / len(values)
    return {
        "mean": f"{mean:.4e}",
        "min":  f"{min(values):.4e}",
        "max":  f"{max(values):.4e}",
        "std":  f"{math.sqrt(var):.4e}",
    }


def _aq_context(request):
    """Shared context builder for dashboard_home and air_quality_api."""
    pollutant = request.GET.get("pollutant", "NO2")
    year = int(request.GET.get("year", 2025))
    season = request.GET.get("season", "Winter")
    source = request.GET.get("source", DATA_SOURCES[0])

    if pollutant not in POLLUTANT_META:
        pollutant = "NO2"
    if season not in SEASONS:
        season = "Winter"
    if source not in DATA_SOURCES:
        source = DATA_SOURCES[0]

    if pollutant in ("CO", "NO2", "O3", "SO2"):
        points = get_csv_points(pollutant, year, season)
        stats = get_csv_statistics(pollutant, year, season)
    else:
        points = build_heat_data(pollutant, year, season)
        stats = compute_stats(pollutant, points)

    meta = POLLUTANT_META[pollutant]

    return {
        "pollutants": list(POLLUTANT_META.keys()),
        "seasons": SEASONS,
        "years": list(range(2018, 2027)),
        "data_sources": DATA_SOURCES,
        "data_source": source,
        "pollutant": pollutant,
        "year": year,
        "season": season,
        "meta": meta,
        "stats": stats,
        "heat_points": points,
    }


# ---------- Views ----------
def dashboard_home(request):
    project_root = Path(settings.BASE_DIR)
    outputs_dir = project_root / "outputs"
    data_dir = project_root / "data"

    datasets = []
    for name, relative_path in DATASET_FILES.items():
        data = _load_json_file(relative_path)
        if data is not None:
            datasets.append({
                "name": name,
                "path": relative_path,
                "count": len(data) if isinstance(data, dict) else 1,
            })

    summary = _build_dashboard_summary()
    status = {
        "project_root": str(project_root),
        "outputs_exists": outputs_dir.exists(),
        "data_exists": data_dir.exists(),
        "files": {
            "outputs": _safe_file_list(outputs_dir),
            "data": _safe_file_list(data_dir),
        },
        "datasets": datasets,
        "summary": summary,
    }

    context = {
        "status": status,
        **_aq_context(request),
        # serialize for the inline <script> in dashboard.html
        "heat_points_json": json.dumps(points_for_template := _aq_context(request)["heat_points"]),
    }
    return render(request, "dashboard.html", context)


def api_project_status(request):
    project_root = Path(settings.BASE_DIR)
    outputs_dir = project_root / "outputs"
    data_dir = project_root / "data"

    datasets = []
    for name, relative_path in DATASET_FILES.items():
        payload = _load_json_file(relative_path)
        if payload is not None:
            datasets.append({
                "name": name,
                "path": relative_path,
                "records": len(payload) if isinstance(payload, dict) else 1,
                "sample": (
                    payload if isinstance(payload, dict) and len(payload) <= 3
                    else list(payload.items())[:3] if isinstance(payload, dict)
                    else payload
                ),
            })

    result = {
        "project_root": str(project_root),
        "outputs_exists": outputs_dir.exists(),
        "data_exists": data_dir.exists(),
        "summary": {
            "outputs_count": len(list(outputs_dir.rglob("*"))) if outputs_dir.exists() else 0,
            "data_count": len(list(data_dir.rglob("*"))) if data_dir.exists() else 0,
        },
        "available_outputs": _safe_file_list(outputs_dir, 50),
        "datasets": datasets,
    }
    return JsonResponse(result)


def api_dataset(request, dataset_name):
    relative_path = DATASET_FILES.get(dataset_name)
    if not relative_path:
        return JsonResponse({"error": "dataset not found"}, status=404)

    payload = _load_json_file(relative_path)
    if payload is None:
        return JsonResponse({"error": "dataset unavailable"}, status=404)

    return JsonResponse({"name": dataset_name, "path": relative_path, "data": payload})


@require_GET
def api_lulc_map(request):
    try:
        year = int(request.GET.get("year", ""))
    except ValueError:
        return JsonResponse({"error": "A valid year is required"}, status=400)

    layer = request.GET.get("layer", "landcover")
    if layer not in {"landcover", "builtup"}:
        return JsonResponse({"error": "layer must be 'landcover' or 'builtup'"}, status=400)

    if not 1995 <= year <= 2026:
        return JsonResponse({"error": "year must be between 1995 and 2026"}, status=400)

    lulc_dir = Path(settings.BASE_DIR) / "outputs" / "lulc"
    raster_path = lulc_dir / f"LULC_LANDSAT_CLASSIFICATION_{year}.tif"
    if not raster_path.exists():
        raster_path = lulc_dir / "sentinel2" / f"LULC_S2_{year}.tif"
    if not raster_path.exists():
        return JsonResponse({"error": f"No land-cover raster is available for {year}"}, status=404)

    with rasterio.open(raster_path) as source:
        if source.crs is None:
            return JsonResponse({"error": f"Land-cover raster for {year} has no coordinate reference system"}, status=422)

        target_crs = "EPSG:4326"
        transform, width, height = calculate_default_transform(
            source.crs,
            target_crs,
            source.width,
            source.height,
            *source.bounds,
        )
        transform, width, height = _limit_raster_dimensions(transform, width, height)
        classes = np.zeros((height, width), dtype=np.float32)
        reproject(
            source=rasterio.band(source, 1),
            destination=classes,
            src_transform=source.transform,
            src_crs=source.crs,
            src_nodata=source.nodata,
            dst_transform=transform,
            dst_crs=target_crs,
            dst_nodata=0,
            resampling=Resampling.nearest,
        )

    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    colors = {1: (239, 68, 68)} if layer == "builtup" else LULC_CLASS_COLORS
    for class_id, color in colors.items():
        mask = np.isclose(classes, class_id)
        rgba[mask, :3] = color
        rgba[mask, 3] = 220

    image_buffer = BytesIO()
    Image.fromarray(rgba).save(image_buffer, format="PNG")
    south, west, north, east = array_bounds(height, width, transform)

    return JsonResponse({
        "year": year,
        "layer": layer,
        "image": base64.b64encode(image_buffer.getvalue()).decode("ascii"),
        "bounds": [[south, west], [north, east]],
    })


@require_GET
def api_lst_map(request):
    try:
        year = int(request.GET.get("year", ""))
    except ValueError:
        return JsonResponse({"error": "A valid year is required"}, status=400)

    if not 1995 <= year <= 2026:
        return JsonResponse({"error": "year must be between 1995 and 2026"}, status=400)

    raster_path = Path(settings.BASE_DIR) / "outputs" / "lst" / f"LST_ANNUAL_{year}.tif"
    if not raster_path.exists():
        return JsonResponse({"error": f"No annual LST raster is available for {year}"}, status=404)

    with rasterio.open(raster_path) as source:
        if source.crs is None:
            return JsonResponse({"error": f"Annual LST raster for {year} has no coordinate reference system"}, status=422)

        transform, width, height = calculate_default_transform(
            source.crs,
            "EPSG:4326",
            source.width,
            source.height,
            *source.bounds,
        )
        transform, width, height = _limit_raster_dimensions(transform, width, height)
        lst = np.full((height, width), np.nan, dtype=np.float32)
        reproject(
            source=rasterio.band(source, 1),
            destination=lst,
            src_transform=source.transform,
            src_crs=source.crs,
            src_nodata=source.nodata,
            dst_transform=transform,
            dst_crs="EPSG:4326",
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )

    valid = np.isfinite(lst) & (lst >= 0) & (lst <= 60)
    if not valid.any():
        return JsonResponse({"error": f"No valid annual LST data is available for {year}"}, status=404)

    palette = np.array([
        [49, 54, 149],
        [69, 117, 180],
        [116, 173, 209],
        [171, 217, 233],
        [255, 255, 191],
        [253, 174, 97],
        [244, 109, 67],
        [165, 0, 38],
    ])
    scaled = np.clip((lst[valid] - 10) / 35, 0, 1) * (len(palette) - 1)
    lower = np.floor(scaled).astype(np.int32)
    upper = np.minimum(lower + 1, len(palette) - 1)
    fraction = (scaled - lower)[:, np.newaxis]
    rgb = np.rint(palette[lower] * (1 - fraction) + palette[upper] * fraction).astype(np.uint8)
    rgba = np.zeros((height, width, 4), dtype=np.uint8)
    rgba[valid, :3] = rgb
    rgba[valid, 3] = 220

    image_buffer = BytesIO()
    Image.fromarray(rgba).save(image_buffer, format="PNG")
    south, west, north, east = array_bounds(height, width, transform)

    return JsonResponse({
        "year": year,
        "variable": "LST",
        "unit": "°C",
        "min": float(lst[valid].min()),
        "max": float(lst[valid].max()),
        "image": base64.b64encode(image_buffer.getvalue()).decode("ascii"),
        "bounds": [[south, west], [north, east]],
    })


@require_GET
def air_quality_api(request):
    ctx = _aq_context(request)
    return JsonResponse({
        "pollutant": ctx["pollutant"],
        "year": ctx["year"],
        "season": ctx["season"],
        "source": ctx["data_source"],
        "unit": ctx["meta"]["unit"],
        "max": ctx["meta"]["max"],
        "palette": ctx["meta"]["palette"],
        "stats": ctx["stats"],
        # "points": ctx["heat_points"],
    })


@require_GET
def api_summary(request):
    summary = _build_dashboard_summary()
    return JsonResponse({"summary": summary, "available_datasets": list(DATASET_FILES.keys())})


# ---------- Express-compatible Air Quality REST Endpoints ----------

@require_GET
def aq_available_api(request):
    return JsonResponse({
        "success": True,
        "data": {
            "pollutants": list(POLLUTANT_META.keys()),
            "years": list(range(2018, 2027)),
            "seasons": SEASONS,
            "data_sources": DATA_SOURCES,
            "total_samples": 3600,
            "center": list(AQ_CENTER)
        }
    })


@require_GET
def aq_map_api(request):
    pollutant = request.GET.get("pollutant")
    year = request.GET.get("year")
    season = request.GET.get("season")

    if not pollutant or not year or not season:
        return JsonResponse({
            "success": False,
            "error": "Missing required parameters: pollutant, year, season"
        }, status=400)

    try:
        yr = int(year)
    except ValueError:
        return JsonResponse({"success": False, "error": "Invalid year format"}, status=400)

    if pollutant in ("CO", "NO2", "O3", "SO2"):
        points = get_csv_points(pollutant, yr, season)
    else:
        points = build_heat_data(pollutant, yr, season)

    meta = POLLUTANT_META.get(pollutant, POLLUTANT_META["NO2"])

    return JsonResponse({
        "success": True,
        "data": {
            "pollutant": pollutant,
            "year": yr,
            "season": season,
            "meta": meta,
            "points": points,
            "center": list(AQ_CENTER)
        }
    })


@require_GET
def aq_statistics_api(request):
    pollutant = request.GET.get("pollutant")
    year = request.GET.get("year")
    season = request.GET.get("season")

    if not pollutant or not year or not season:
        return JsonResponse({
            "success": False,
            "error": "Missing required parameters: pollutant, year, season"
        }, status=400)

    try:
        yr = int(year)
    except ValueError:
        return JsonResponse({"success": False, "error": "Invalid year format"}, status=400)

    if pollutant in ("CO", "NO2", "O3", "SO2"):
        stats = get_csv_statistics(pollutant, yr, season)
    else:
        points = build_heat_data(pollutant, yr, season)
        stats = compute_stats(pollutant if pollutant in POLLUTANT_META else "NO2", points)

    return JsonResponse({
        "success": True,
        "data": {
            "pollutant": pollutant,
            "year": yr,
            "season": season,
            "statistics": stats
        }
    })


@require_GET
def aq_trend_api(request):
    pollutant = request.GET.get("pollutant")
    if not pollutant:
        return JsonResponse({
            "success": False,
            "error": "Missing required parameter: pollutant"
        }, status=400)

    if pollutant in ("CO", "NO2", "O3", "SO2"):
        trends = get_csv_trend(pollutant)
    else:
        trends = []
        pmax = POLLUTANT_META.get(pollutant, {}).get("max", 50)
        for yr in range(2018, 2027):
            yr_means = []
            for s in SEASONS:
                pts = build_heat_data(pollutant, yr, s, n=100)
                yr_means.append(sum(p[2] * pmax for p in pts) / len(pts))
            avg = sum(yr_means) / len(yr_means)
            trends.append({
                "year": yr,
                "mean": round(avg, 2),
                "min": round(avg * 0.45, 2),
                "max": round(avg * 1.65, 2)
            })

    return JsonResponse({
        "success": True,
        "data": {
            "pollutant": pollutant,
            "trends": trends
        }
    })


@require_GET
def aq_seasonal_api(request):
    pollutant = request.GET.get("pollutant")
    year = request.GET.get("year")

    if not pollutant or not year:
        return JsonResponse({
            "success": False,
            "error": "Missing required parameters: pollutant, year"
        }, status=400)

    try:
        yr = int(year)
    except ValueError:
        return JsonResponse({"success": False, "error": "Invalid year format"}, status=400)

    if pollutant in ("CO", "NO2", "O3", "SO2"):
        seasonal_breakdown = get_csv_seasonal(pollutant, yr)
    else:
        seasonal_breakdown = {}
        pmax = POLLUTANT_META.get(pollutant, {}).get("max", 50)
        for s in SEASONS:
            pts = build_heat_data(pollutant, yr, s, n=150)
            stats = compute_stats(pollutant if pollutant in POLLUTANT_META else "NO2", pts)
            seasonal_breakdown[s] = {
                "mean": stats["mean"],
                "max": stats["max"],
                "min": stats["min"],
                "std": stats["std"]
            }

    return JsonResponse({
        "success": True,
        "data": {
            "pollutant": pollutant,
            "year": yr,
            "seasonal": seasonal_breakdown
        }
    })


@require_GET
def aq_hotspot_api(request):
    pollutant = request.GET.get("pollutant")
    year = request.GET.get("year")
    season = request.GET.get("season", "Winter")

    if not pollutant or not year:
        return JsonResponse({
            "success": False,
            "error": "Missing required parameters: pollutant, year"
        }, status=400)

    try:
        yr = int(year)
    except ValueError:
        return JsonResponse({"success": False, "error": "Invalid year format"}, status=400)

    hotspot_points = get_hotspot_points_from_raster(pollutant, yr, season)
    summary = get_hotspot_raster_summary(pollutant, yr)

    return JsonResponse({
        "success": True,
        "data": {
            "pollutant": pollutant,
            "year": yr,
            "season": season,
            "hotspot_count": len(hotspot_points),
            "points": hotspot_points,
            "raster_info": summary
        }
    })

@require_GET
def aq_hotspot_raster_png(request):
    pollutant = request.GET.get("pollutant")
    year = request.GET.get("year")
    # season optional, not needed for raster image
    if not pollutant or not year:
        return HttpResponse(status=400)
    try:
        yr = int(year)
    except ValueError:
        return HttpResponse(status=400)
    raster = read_hotspot_raster(pollutant, yr)
    if not raster:
        return HttpResponse(status=404)
    if raster.get("fallback"):
        # placeholder transparent image
        img = Image.new('RGBA', (256, 256), color=(200, 200, 200, 0))
    else:
        data = raster.get("data")
        if data is None:
            return HttpResponse(status=404)
        import matplotlib.pyplot as plt
        
        arr = data.astype(np.float32)
        nodata = raster.get("nodata")
        mask = np.zeros(arr.shape, dtype=bool)
        if nodata is not None:
            mask = (arr == nodata)
            arr[mask] = np.nan
            
        vmin = np.nanmin(arr)
        vmax = np.nanmax(arr)
        if vmax - vmin < 1e-6:
            norm = np.zeros_like(arr, dtype=np.float32)
        else:
            norm = (arr - vmin) / (vmax - vmin)
            
        from matplotlib.colors import LinearSegmentedColormap
        
        # Colors: Green (low), Yellow (mod), Orange (mod-high), Red (high)
        cmap_colors = ["#10b981", "#eab308", "#f97316", "#dc2626"]
        cmap = LinearSegmentedColormap.from_list("custom_aqi", cmap_colors)
        
        rgba = cmap(norm)  # This applies colormap, result is shape (H, W, 4) in 0-1
        rgba[np.isnan(norm)] = [0, 0, 0, 0] # Make nodata/NaNs completely transparent
        
        img_arr = (rgba * 255).astype(np.uint8)
        img = Image.fromarray(img_arr, mode='RGBA')
    buf = BytesIO()
    img.save(buf, format='PNG')
    buf.seek(0)
    return HttpResponse(buf.read(), content_type='image/png')


@require_GET
def aq_anomaly_api(request):
    pollutant = request.GET.get("pollutant")
    year = request.GET.get("year")
    season = request.GET.get("season")

    if not pollutant or not year or not season:
        return JsonResponse({
            "success": False,
            "error": "Missing required parameters: pollutant, year, season"
        }, status=400)

    try:
        yr = int(year)
    except ValueError:
        return JsonResponse({"success": False, "error": "Invalid year format"}, status=400)

    pts = build_heat_data(pollutant, yr, season)
    anomalies = []
    pmax = POLLUTANT_META.get(pollutant, {}).get("max", 50)
    for p in pts:
        anomaly_val = (p[2] - 0.5) * pmax
        if abs(anomaly_val) > pmax * 0.2:
            anomalies.append([p[0], p[1], round(anomaly_val, 2)])

    return JsonResponse({
        "success": True,
        "data": {
            "pollutant": pollutant,
            "year": yr,
            "season": season,
            "anomalies": anomalies
        }
    })


@require_GET
def aq_correlation_api(request):
    data = _load_json_file("outputs/data/correlations.json") or [
        {"label_a": "PM2.5", "label_b": "NDBI", "r": 0.72},
        {"label_a": "NO2", "label_b": "LST", "r": 0.68},
        {"label_a": "SO2", "label_b": "NDVI", "r": -0.54}
    ]
    return JsonResponse({"success": True, "data": data})


@require_GET
def aq_all_season_api(request):
    matrix = {}
    for yr in range(2018, 2027):
        matrix[yr] = {}
        for p in POLLUTANT_META.keys():
            matrix[yr][p] = {}
            for s in SEASONS:
                pts = build_heat_data(p, yr, s, n=50)
                vals = [pt[2] * POLLUTANT_META[p]["max"] for pt in pts]
                matrix[yr][p][s] = round(sum(vals) / len(vals), 2)

    return JsonResponse({"success": True, "data": matrix})


@require_GET
def aq_metadata_api(request):
    return JsonResponse({
        "success": True,
        "data": {
            "pollutants": POLLUTANT_META,
            "seasons": SEASONS,
            "center": list(AQ_CENTER),
            "data_sources": DATA_SOURCES
        }
    })


@require_GET
def aq_list_api(request):
    return JsonResponse({
        "success": True,
        "data": {
            "pollutants": list(POLLUTANT_META.keys()),
            "years": list(range(2018, 2027)),
            "seasons": SEASONS,
            "data_sources": DATA_SOURCES
        }
    })
