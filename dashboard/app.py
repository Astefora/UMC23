"""
Addis Ababa Urban Dynamics Dashboard
- Professional light interface
- Modern header and matching sidebar brand area
- White sidebar controls and white analytical content
- GEE Analysis Maps: Air Quality, UHI, LST, LULC, Urban Expansion (2015–Present)
- Side-by-Side: Raw Satellite Map vs. Analyzed Map
- 1-to-1 & 3-Way Correlation

Run with:
    python -m streamlit run backend/dashboard/app.py
"""

from __future__ import annotations

import json
import math
import os
import sys
import warnings
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

warnings.filterwarnings("ignore", message=".*use_container_width.*")
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import folium
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

try:
    from streamlit_folium import st_folium
    HAS_ST_FOLIUM = True
except ImportError:
    HAS_ST_FOLIUM = False

PACKAGE_ROOT = Path(__file__).resolve().parent.parent

if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from urban_monitoring.version import __version__
from urban_monitoring.configuration import Configuration
from urban_monitoring.aoi import AOIManager

try:
    from urban_monitoring.gee import (
        DEFAULT_GEE_PROJECT,
        authenticate_and_initialize,
    )
    HAS_GEE_HELPER = True
except ImportError:
    DEFAULT_GEE_PROJECT = "curious-skyline-425113-h6"
    authenticate_and_initialize = None
    HAS_GEE_HELPER = False

try:
    import ee
    HAS_EE = True
except ImportError:
    HAS_EE = False

try:
    from urban_monitoring.ethiopian_calendar import (
        format_ethiopian_date,
        current_ethiopian_year,
    )
    HAS_ETH_CAL = True
except ImportError:
    HAS_ETH_CAL = False


# =========================================================================== #
# EXPLICIT ADDIS ABABA SHAPEFILE BOUNDARY (hard clip source)
# =========================================================================== #

ADDIS_SHAPEFILE_CANDIDATES = [
    Path(r"C:\Users\HP\Desktop\urban_monitaring_New-master\urban_monitaring_New-master\backend\data\Addis_Ababa.shp"),
    PACKAGE_ROOT / "data" / "Addis_Ababa.shp",
    PACKAGE_ROOT.parent / "data" / "Addis_Ababa.shp",
    Path("backend/data/Addis_Ababa.shp"),
    Path("data/Addis_Ababa.shp"),
]


def _resolve_addis_shp() -> Optional[Path]:
    """Find the exact Addis_Ababa.shp file. Requires .dbf companion to exist."""
    for p in ADDIS_SHAPEFILE_CANDIDATES:
        try:
            if p.exists() and p.with_suffix(".dbf").exists():
                return p
        except Exception:
            continue
    return None


def _load_boundary_geojson() -> Tuple[Optional[dict], Optional[list], Optional[List[float]], Optional[float]]:
    """
    Load the Addis_Ababa.shp polygon and return:
      (aoi_geojson_dict, aoi_bounds_list, centroid_latlon, area_km2)

    Every map overlay and every statistic will be clipped to THIS polygon.
    Returns (None, None, None, None) only if the shapefile truly cannot be read.
    """
    import geopandas as gpd  # local import so the UI shows no errors if missing

    shp_path = _resolve_addis_shp()
    if shp_path is None:
        return None, None, None, None

    gdf = gpd.read_file(shp_path)

    # Repair invalid geometries then dissolve to a single multi/single polygon
    gdf = gdf[["geometry"]].copy()
    gdf["geometry"] = gdf["geometry"].buffer(0)
    gdf = gdf.to_crs("EPSG:4326")
    dissolved = gdf.dissolve()
    dissolved["geometry"] = dissolved["geometry"].buffer(0)

    aoi_geojson = json.loads(dissolved.to_json(default=str))

    minx, miny, maxx, maxy = dissolved.total_bounds
    aoi_bounds = [[miny, minx], [maxy, maxx]]

    # Area in km² using an equal-area projection
    try:
        area_km2 = float(dissolved.to_crs("EPSG:32637").area.sum() / 1e6)
    except Exception:
        area_km2 = float("nan")

    # Centroid in lat/lon
    try:
        c = dissolved.geometry.unary_union.centroid
        centroid = [float(c.y), float(c.x)]  # [lat, lon]
    except Exception:
        centroid = [(miny + maxy) / 2.0, (minx + maxx) / 2.0]

    return aoi_geojson, aoi_bounds, centroid, area_km2


# =========================================================================== #
# SEASONS & CHART STYLING
# =========================================================================== #

SEASONS = {
    "Annual (Full Year)": ("01-01", "12-31"),
    "Belg (Feb–May)": ("02-01", "05-31"),
    "Kiremt (Jun–Sep)": ("06-01", "09-30"),
    "Bega Dry (Oct–Jan)": ("10-01", "12-31"),
}

MONTH_NAMES = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]

AQ_PARAMETERS = {
    "NO₂": {"unit": "µmol/m²", "color": "#16877F", "min": 25.0, "max": 115.0},
    "SO₂": {"unit": "mmol/m²", "color": "#2878A5", "min": 0.0, "max": 0.5},
    "O₃": {"unit": "mol/m²", "color": "#478A64", "min": 0.11, "max": 0.14},
    "PM2.5": {"unit": "µg/m³", "color": "#D97706", "min": 8.0, "max": 55.0},
    "PM10": {"unit": "µg/m³", "color": "#8B6BA8", "min": 15.0, "max": 95.0},
}

PALETTE = [
    "#16877F",
    "#2878A5",
    "#D97706",
    "#478A64",
    "#8B6BA8",
]

CURRENT_YEAR = datetime.now().year

MAP_LEGENDS = {
    "aq": {
        "title": "Air Quality",
        "items": [
            ("#0284C7", "Low"),
            ("#16A34A", "Moderate"),
            ("#FACC15", "Elevated"),
            ("#F97316", "High"),
            ("#DC2626", "Very High"),
        ],
    },
    "uhi": {
        "title": "UHI Anomaly (°C)",
        "items": [
            ("#0284C7", "≤ −2 °C"),
            ("#38BDF8", "−2 to 0 °C"),
            ("#FDE047", "0 to +2 °C"),
            ("#F97316", "+2 to +4 °C"),
            ("#DC2626", "≥ +4 °C"),
        ],
    },
    "lst": {
        "title": "LST (°C)",
        "items": [
            ("#2563EB", "≤ 20 °C"),
            ("#22C55E", "20–25 °C"),
            ("#FACC15", "25–30 °C"),
            ("#F97316", "30–34 °C"),
            ("#DC2626", "≥ 34 °C"),
        ],
    },
    "lulc": {
        "title": "LULC Classes",
        "items": [
            ("#419bdf", "Water"),
            ("#397d49", "Trees / Forest"),
            ("#88b053", "Grass"),
            ("#e49635", "Crops"),
            ("#dfc35a", "Shrub / Scrub"),
            ("#c4281b", "Built-up"),
            ("#a59b8f", "Bare Ground"),
            ("#7a87c6", "Flooded Vegetation"),
            ("#b39fe1", "Snow / Ice"),
        ],
    },
    "expansion": {
        "title": "Urban Expansion",
        "items": [
            ("#E2E8F0", "Non-Built-up"),
            ("#2878A5", "2015 Built-up"),
            ("#DC2626", "Expanded Built-up"),
        ],
    },
    "raw": {
        "title": "True Color RGB",
        "items": [
            ("#1E3A5F", "Water / Shadow"),
            ("#2E6F40", "Vegetation"),
            ("#C2A878", "Soil / Built-up"),
            ("#F8FAFC", "Bright Roof / Cloud"),
        ],
    },
}


def _safe_size(col) -> int:
    try:
        return int(col.size().getInfo() or 0)
    except Exception:
        return 0


def _date_window(year: int, filter_by: str, month_name: str, season_name: str) -> Tuple[str, str]:
    if filter_by == "Month":
        m_idx = MONTH_NAMES.index(month_name) + 1 if month_name in MONTH_NAMES else 1
        m_str = f"{m_idx:02d}"
        last_day = 28 if m_idx == 2 else 30 if m_idx in (4, 6, 9, 11) else 31
        sd, ed = f"{year}-{m_str}-01", f"{year}-{m_str}-{last_day:02d}"
    elif filter_by == "Season":
        d0, d1 = SEASONS.get(season_name, ("01-01", "12-31"))
        sd, ed = f"{year}-{d0}", f"{year}-{d1}"
    else:
        sd, ed = f"{year}-01-01", f"{year}-12-31"

    return sd, ed


def clean_chart(fig, title: str = "", height: int = 360):
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(
                color="#263F4D",
                size=14,
                family="Inter, Segoe UI, sans-serif",
            ),
        ),
        height=height,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#F8FAFC",
        font=dict(
            color="#263F4D",
            size=12,
            family="Inter, Segoe UI, sans-serif",
        ),
        legend=dict(
            bgcolor="#FFFFFF",
            bordercolor="#E1E8ED",
            borderwidth=1,
            font=dict(color="#263F4D", size=11),
        ),
        margin=dict(l=46, r=20, t=46, b=40),
    )

    fig.update_xaxes(
        gridcolor="#E5EBEF",
        linecolor="#B8C7D0",
        tickfont=dict(color="#263F4D"),
        title_font=dict(color="#263F4D"),
    )

    fig.update_yaxes(
        gridcolor="#E5EBEF",
        linecolor="#B8C7D0",
        tickfont=dict(color="#263F4D"),
        title_font=dict(color="#263F4D"),
    )

    return fig


def make_series_chart(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    chart_type: str,
    title: str,
    color: str = "#16877F",
    height: int = 320,
):
    sub = df.dropna(subset=[y_col]).copy()
    if sub.empty:
        fig = go.Figure()
        fig.add_annotation(text="No data available", showarrow=False)
        return clean_chart(fig, title, height)

    if chart_type == "Bar":
        fig = px.bar(sub, x=x_col, y=y_col, color_discrete_sequence=[color])
    elif chart_type == "Area":
        fig = px.area(sub, x=x_col, y=y_col, markers=True, color_discrete_sequence=[color])
    else:
        fig = px.line(sub, x=x_col, y=y_col, markers=True, color_discrete_sequence=[color])
        fig.update_traces(line=dict(width=2.8), marker=dict(size=8))

    return clean_chart(fig, title, height)


# =========================================================================== #
# CORRELATION STATS
# =========================================================================== #

def _rankdata(arr: np.ndarray) -> np.ndarray:
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(arr) + 1, dtype=float)

    _, inv, counts = np.unique(
        arr,
        return_inverse=True,
        return_counts=True,
    )

    avg = np.bincount(inv, weights=ranks) / counts

    return avg[inv]


def _betainc_approx(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0

    if x >= 1.0:
        return 1.0

    lbeta = (
        math.lgamma(a)
        + math.lgamma(b)
        - math.lgamma(a + b)
    )

    front = math.exp(
        a * math.log(x)
        + b * math.log(1.0 - x)
        - lbeta
    ) / a

    f, c, d = 1.0, 1.0, 0.0

    for m in range(1, 100):
        m2 = 2 * m

        aa = (
            m * (b - m) * x
            / ((a + m2 - 1.0) * (a + m2))
        )

        d = 1.0 + aa * d

        if abs(d) < 1e-30:
            d = 1e-30

        c = 1.0 + aa / c

        if abs(c) < 1e-30:
            c = 1e-30

        d = 1.0 / d
        f *= d * c

        aa2 = (
            -(a + m) * (a + b + m) * x
            / ((a + m2) * (a + m2 + 1.0))
        )

        d = 1.0 + aa2 * d

        if abs(d) < 1e-30:
            d = 1e-30

        c = 1.0 + aa2 / c

        if abs(c) < 1e-30:
            c = 1e-30

        d = 1.0 / d
        delta = d * c
        f *= delta

        if abs(delta - 1.0) < 1e-9:
            break

    return min(1.0, max(0.0, front * (f - 1.0)))


def pairwise_stats(x: pd.Series, y: pd.Series) -> dict:
    df = pd.DataFrame({"x": x, "y": y}).dropna()
    n = len(df)

    if n < 3:
        return {
            "n": n,
            "r": np.nan,
            "r2": np.nan,
            "rho": np.nan,
            "p": np.nan,
            "slope": np.nan,
            "intercept": np.nan,
        }

    xv = df["x"].to_numpy(dtype=float)
    yv = df["y"].to_numpy(dtype=float)

    dx = xv - xv.mean()
    dy = yv - yv.mean()

    denom = math.sqrt(
        float(np.sum(dx ** 2) * np.sum(dy ** 2))
    )

    r = (
        max(-1.0, min(1.0, float(np.sum(dx * dy) / denom)))
        if denom > 1e-12
        else 0.0
    )

    r2 = r ** 2

    rx = _rankdata(xv)
    ry = _rankdata(yv)

    rdx = rx - rx.mean()
    rdy = ry - ry.mean()

    rdenom = math.sqrt(
        float(np.sum(rdx ** 2) * np.sum(rdy ** 2))
    )

    rho = (
        max(-1.0, min(1.0, float(np.sum(rdx * rdy) / rdenom)))
        if rdenom > 1e-12
        else 0.0
    )

    if abs(r) >= 0.999999:
        p_val = 0.0
    else:
        t_stat = (
            abs(r)
            * math.sqrt((n - 2) / max(1.0 - r2, 1e-12))
        )

        df_deg = n - 2

        p_val = min(
            1.0,
            max(
                0.0,
                _betainc_approx(
                    0.5 * df_deg,
                    0.5,
                    df_deg / (df_deg + t_stat ** 2),
                ),
            ),
        )

    slope = (
        float(np.sum(dx * dy) / np.sum(dx ** 2))
        if float(np.sum(dx ** 2)) > 1e-12
        else 0.0
    )

    intercept = float(yv.mean() - slope * xv.mean())

    return {
        "n": n,
        "r": r,
        "r2": r2,
        "rho": rho,
        "p": p_val,
        "slope": slope,
        "intercept": intercept,
    }


def corr_strength(r: float) -> str:
    if np.isnan(r):
        return "N/A"

    mag = (
        "Strong" if abs(r) >= 0.7
        else "Moderate" if abs(r) >= 0.4
        else "Weak" if abs(r) >= 0.2
        else "Low"
    )

    return f"{mag} {'+' if r >= 0 else '−'}"


# =========================================================================== #
# GEE & AOI FUNCTIONS
# =========================================================================== #

@st.cache_resource(show_spinner="Connecting to Google Earth Engine...")
def init_gee(project_id: str) -> Tuple[bool, str]:

    if not HAS_EE:
        return False, "earthengine-api not installed"

    proj = (project_id or DEFAULT_GEE_PROJECT).strip()

    if HAS_GEE_HELPER and authenticate_and_initialize is not None:
        ok = authenticate_and_initialize(
            project=proj,
            quiet=False,
        )

        return (
            (True, f"Connected ({proj})")
            if ok
            else (False, f"Authenticate '{proj}' in terminal")
        )

    try:
        ee.Initialize(project=proj)
        return True, f"Connected ({proj})"

    except Exception as exc:
        return False, f"Init error: {exc}"


def _strip_z(c):
    """Drop Z/M values so every vertex is exactly [lon, lat] (Earth Engine requires 2 numbers per point)."""
    if isinstance(c, (list, tuple)) and c and isinstance(c[0], (int, float)):
        return [float(c[0]), float(c[1])]
    if isinstance(c, (list, tuple)):
        return [_strip_z(x) for x in c]
    return c


def _aoi_geometry(
    aoi_geojson_str: str,
    fallback_bounds: Optional[list] = None,
):
    """
    Build an ee.Geometry from the AOI GeoJSON. ALWAYS prefer the real
    polygon/multipolygon so every layer is clipped to the Addis Ababa
    shapefile boundary. Only fall back to the bounding rectangle if no
    polygon coordinates are available at all.
    """
    gj = json.loads(aoi_geojson_str)

    def _extract(obj):
        if not isinstance(obj, dict):
            return None
        t = obj.get("type")
        if t in ("Polygon", "MultiPolygon") and obj.get("coordinates"):
            return obj
        if t == "Feature" and isinstance(obj.get("geometry"), dict):
            return _extract(obj["geometry"])
        if t == "GeometryCollection":
            for g in obj.get("geometries", []):
                found = _extract(g)
                if found:
                    return found
        if t == "FeatureCollection":
            for f in obj.get("features", []):
                found = _extract(f)
                if found:
                    return found
        if "geometry" in obj:
            return _extract(obj["geometry"])
        return None

    geom = _extract(gj)

    if isinstance(geom, dict):
        gtype = geom.get("type")
        coords = _strip_z(geom.get("coordinates"))
        try:
            if gtype == "Polygon" and coords:
                return ee.Geometry.Polygon(coords, proj=None, geodesic=False, evenOdd=True)
            if gtype == "MultiPolygon" and coords:
                return ee.Geometry.MultiPolygon(coords, proj=None, geodesic=False, evenOdd=True)
        except Exception:
            pass

    if fallback_bounds and len(fallback_bounds) == 2:
        (miny, minx), (maxy, maxx) = fallback_bounds
        return ee.Geometry.Rectangle([
            float(minx),
            float(miny),
            float(maxx),
            float(maxy),
        ])

    return ee.Geometry.Rectangle([
        38.63,
        8.83,
        38.91,
        9.10,
    ])


def _tile_url(ee_img, vis_params: dict) -> str:
    aoi = _aoi_geometry(
        AOI_GEOJSON_STR,
        list(AOI_BOUNDS_TUPLE) if AOI_BOUNDS_TUPLE else None,
    )
    boundary_mask = ee.Image.constant(1).clip(aoi)
    ee_img = ee_img.updateMask(boundary_mask)
    return ee_img.getMapId(vis_params)["tile_fetcher"].url_format


def _landsat_lst_c(aoi, sd: str, ed: str, year: int):
    """Build a single-band Landsat LST (°C) image without mixing incompatible sensor bands."""
    def _from_l89(col):
        return col.map(lambda img: img.select(["ST_B10"], ["LST_K"]).toFloat())

    def _from_l57(col):
        return col.map(lambda img: img.select(["ST_B6"], ["LST_K"]).toFloat())

    l89 = (
        ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
        .merge(ee.ImageCollection("LANDSAT/LC09/C02/T1_L2"))
        .filterBounds(aoi)
        .filterDate(sd, ed)
        .filter(ee.Filter.lt("CLOUD_COVER", 50))
    )

    if year >= 2013 and _safe_size(l89) > 0:
        lst_col = _from_l89(l89)
    else:
        l57 = (
            ee.ImageCollection("LANDSAT/LE07/C02/T1_L2")
            .merge(ee.ImageCollection("LANDSAT/LT05/C02/T1_L2"))
            .filterBounds(aoi)
            .filterDate(sd, ed)
            .filter(ee.Filter.lt("CLOUD_COVER", 55))
        )
        if _safe_size(l57) > 0:
            lst_col = _from_l57(l57)
        else:
            f_sd = f"{max(2000, year - 1)}-01-01"
            f_ed = f"{min(CURRENT_YEAR, year + 1)}-12-31"
            l89_f = (
                ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
                .merge(ee.ImageCollection("LANDSAT/LC09/C02/T1_L2"))
                .filterBounds(aoi)
                .filterDate(f_sd, f_ed)
                .filter(ee.Filter.lt("CLOUD_COVER", 65))
            )
            if _safe_size(l89_f) > 0:
                lst_col = _from_l89(l89_f)
            else:
                l57_f = (
                    ee.ImageCollection("LANDSAT/LE07/C02/T1_L2")
                    .merge(ee.ImageCollection("LANDSAT/LT05/C02/T1_L2"))
                    .filterBounds(aoi)
                    .filterDate(f_sd, f_ed)
                    .filter(ee.Filter.lt("CLOUD_COVER", 65))
                )
                lst_col = _from_l57(l57_f)

    med_k = lst_col.median().clip(aoi).select("LST_K")
    return (
        med_k.multiply(0.00341802)
        .add(149.0)
        .subtract(273.15)
        .rename("LST")
        .clip(aoi)
    )


def _aq_gee_layer(aoi, sd: str, ed: str, year: int, param: str):
    cfg = AQ_PARAMETERS.get(param, AQ_PARAMETERS["NO₂"])
    palette = ["#0284C7", "#16A34A", "#FACC15", "#F97316", "#DC2626"]
    vis = {"min": cfg["min"], "max": cfg["max"], "palette": palette}

    if param == "SO₂":
        col = (
            ee.ImageCollection("COPERNICUS/S5P/OFFL/L3_SO2")
            .filterBounds(aoi)
            .filterDate(sd, ed)
            .select("SO2_column_number_density")
        )
        if _safe_size(col) == 0:
            col = (
                ee.ImageCollection("COPERNICUS/S5P/OFFL/L3_SO2")
                .filterBounds(aoi)
                .filterDate(f"{max(2018, year - 1)}-01-01", f"{min(CURRENT_YEAR, year + 1)}-12-31")
                .select("SO2_column_number_density")
            )
        img = col.mean().multiply(1e3).rename("AQ").clip(aoi)
        scale, crs = 1113, "EPSG:4326"
    elif param == "O₃":
        col = (
            ee.ImageCollection("COPERNICUS/S5P/OFFL/L3_O3")
            .filterBounds(aoi)
            .filterDate(sd, ed)
            .select("O3_column_number_density")
        )
        if _safe_size(col) == 0:
            col = (
                ee.ImageCollection("COPERNICUS/S5P/OFFL/L3_O3")
                .filterBounds(aoi)
                .filterDate(f"{max(2018, year - 1)}-01-01", f"{min(CURRENT_YEAR, year + 1)}-12-31")
                .select("O3_column_number_density")
            )
        img = col.mean().rename("AQ").clip(aoi)
        scale, crs = 1113, "EPSG:4326"
    elif param in ("PM2.5", "PM10"):
        ghap = (
            ee.ImageCollection("projects/sat-io/open-datasets/GHAP/GHAP_M1K_PM25")
            .filterBounds(aoi)
            .filterDate(sd, ed)
        )
        if _safe_size(ghap) > 0:
            base_pm = ghap.mean().multiply(0.1)
        else:
            aer = (
                ee.ImageCollection("COPERNICUS/S5P/OFFL/L3_AER_AI")
                .filterBounds(aoi)
                .filterDate(sd, ed)
                .select("absorbing_aerosol_index")
            )
            if _safe_size(aer) == 0:
                aer = (
                    ee.ImageCollection("COPERNICUS/S5P/OFFL/L3_AER_AI")
                    .filterBounds(aoi)
                    .filterDate(f"{max(2018, year - 1)}-01-01", f"{min(CURRENT_YEAR, year + 1)}-12-31")
                    .select("absorbing_aerosol_index")
                )
            base_pm = aer.mean().max(0.0).multiply(18.0).add(12.0)

        img = (base_pm.multiply(1.75) if param == "PM10" else base_pm).rename("AQ").clip(aoi)
        scale, crs = 1000, "EPSG:4326"
    else:
        col = (
            ee.ImageCollection("COPERNICUS/S5P/OFFL/L3_NO2")
            .filterBounds(aoi)
            .filterDate(sd, ed)
            .select("tropospheric_NO2_column_number_density")
        )
        if _safe_size(col) == 0:
            col = (
                ee.ImageCollection("COPERNICUS/S5P/OFFL/L3_NO2")
                .filterBounds(aoi)
                .filterDate(f"{max(2018, year - 1)}-01-01", f"{min(CURRENT_YEAR, year + 1)}-12-31")
                .select("tropospheric_NO2_column_number_density")
            )
        img = col.mean().multiply(1e6).rename("AQ").clip(aoi)
        scale, crs = 1113, "EPSG:4326"

    aq_stats = (
        img.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=aoi,
            scale=scale,
            crs=crs,
            maxPixels=1e9,
        ).getInfo()
        or {}
    )
    mean_v = aq_stats.get("AQ")
    return _tile_url(img, vis), (float(mean_v) if mean_v is not None else None)


def _builtup_gee_for_year(aoi, year: int, sd: str, ed: str):
    """Return (builtup_binary_0_1_image, lulc_image, lulc_vis_params) safely without empty date errors."""
    lulc_vis = {
        "min": 0,
        "max": 8,
        "palette": [
            "#419bdf",
            "#397d49",
            "#88b053",
            "#7a87c6",
            "#e49635",
            "#dfc35a",
            "#c4281b",
            "#a59b8f",
            "#b39fe1",
        ],
    }

    eff_sd = "2015-06-27" if sd < "2015-06-27" else sd
    eff_ed = "2015-12-31" if ed < "2015-06-27" else ed

    if year >= 2015:
        dw = (
            ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1")
            .filterBounds(aoi)
            .filterDate(eff_sd, eff_ed)
            .select("label")
        )
        if _safe_size(dw) == 0:
            dw = (
                ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1")
                .filterBounds(aoi)
                .filterDate(
                    "2015-06-27" if year <= 2016 else f"{year - 1}-01-01",
                    f"{min(CURRENT_YEAR, year + 1)}-12-31",
                )
                .select("label")
            )
        if _safe_size(dw) > 0:
            lulc = dw.mode().clip(aoi)
            built = lulc.eq(6).unmask(0).rename("built").clip(aoi)
            return built, lulc, lulc_vis

    l8_sd = f"{max(2013, year - 1)}-01-01"
    l8_ed = f"{min(CURRENT_YEAR, year + 1)}-12-31"
    l8 = (
        ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
        .filterBounds(aoi)
        .filterDate(l8_sd, l8_ed)
        .filter(ee.Filter.lt("CLOUD_COVER", 60))
    )
    if _safe_size(l8) > 0:
        med = l8.median().clip(aoi)
        nir = med.select("SR_B5").toFloat().multiply(0.0000275).add(-0.2)
        swir = med.select("SR_B6").toFloat().multiply(0.0000275).add(-0.2)
        ndbi = swir.subtract(nir).divide(swir.add(nir).max(1e-4))
        built = ndbi.gt(0.02).unmask(0).rename("built").clip(aoi)
    else:
        built = ee.Image.constant(0).clip(aoi).rename("built")

    pseudo_lulc = built.multiply(6).toInt().clip(aoi)
    return built, pseudo_lulc, lulc_vis


@st.cache_data(
    ttl=1800,
    show_spinner="Querying GEE raw satellite images (Landsat / Sentinel / MODIS)...",
)
def fetch_raw_satellite_url(
    project_id: str,
    year: int,
    season_name: str,
    sat_source: str,
    aoi_geojson_str: str,
    fallback_bounds: tuple,
) -> Optional[str]:

    init_gee(project_id)

    aoi = _aoi_geometry(
        aoi_geojson_str,
        list(fallback_bounds) if fallback_bounds else None,
    )

    d0, d1 = SEASONS.get(
        season_name,
        ("01-01", "12-31"),
    )

    if sat_source == "Sentinel-2":

        col = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(aoi)
            .filterDate(f"{year}-{d0}", f"{year}-{d1}")
            .filter(
                ee.Filter.lt(
                    "CLOUDY_PIXEL_PERCENTAGE",
                    40,
                )
            )
            .select(["B4", "B3", "B2"])
        )

        if _safe_size(col) == 0:

            col = (
                ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
                .filterBounds(aoi)
                .filterDate(
                    f"{max(2017, year - 1)}-01-01",
                    f"{min(CURRENT_YEAR, year + 1)}-12-31",
                )
                .filter(
                    ee.Filter.lt(
                        "CLOUDY_PIXEL_PERCENTAGE",
                        55,
                    )
                )
                .select(["B4", "B3", "B2"])
            )

        img = col.median().multiply(0.0001).clip(aoi)

        return _tile_url(
            img,
            {
                "bands": ["B4", "B3", "B2"],
                "min": 0.02,
                "max": 0.30,
            },
        )

    if sat_source == "MODIS":

        col = (
            ee.ImageCollection("MODIS/061/MOD09GA")
            .filterBounds(aoi)
            .filterDate(f"{year}-{d0}", f"{year}-{d1}")
            .select([
                "sur_refl_b01",
                "sur_refl_b04",
                "sur_refl_b03",
            ])
        )

        if _safe_size(col) == 0:

            col = (
                ee.ImageCollection("MODIS/061/MOD09GA")
                .filterBounds(aoi)
                .filterDate(
                    f"{max(2014, year - 1)}-01-01",
                    f"{min(CURRENT_YEAR, year + 1)}-12-31",
                )
                .select([
                    "sur_refl_b01",
                    "sur_refl_b04",
                    "sur_refl_b03",
                ])
            )

        img = col.median().multiply(0.0001).clip(aoi)

        return _tile_url(
            img,
            {
                "bands": [
                    "sur_refl_b01",
                    "sur_refl_b04",
                    "sur_refl_b03",
                ],
                "min": 0.02,
                "max": 0.32,
            },
        )

    col = (
        ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
        .merge(
            ee.ImageCollection("LANDSAT/LC09/C02/T1_L2")
        )
        .filterBounds(aoi)
        .filterDate(f"{year}-{d0}", f"{year}-{d1}")
        .filter(ee.Filter.lt("CLOUD_COVER", 45))
    )

    if _safe_size(col) == 0:

        col = (
            ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
            .merge(
                ee.ImageCollection("LANDSAT/LC09/C02/T1_L2")
            )
            .filterBounds(aoi)
            .filterDate(
                f"{max(2014, year - 1)}-01-01",
                f"{min(CURRENT_YEAR, year + 1)}-12-31",
            )
            .filter(ee.Filter.lt("CLOUD_COVER", 60))
        )

    sr = (
        col.median()
        .select(["SR_B4", "SR_B3", "SR_B2"])
        .multiply(0.0000275)
        .add(-0.2)
        .clip(aoi)
    )

    return _tile_url(
        sr,
        {
            "bands": ["SR_B4", "SR_B3", "SR_B2"],
            "min": 0.02,
            "max": 0.28,
        },
    )


@st.cache_data(
    ttl=1800,
    show_spinner="Computing Addis Ababa LULC, LST, UHI & Air Quality...",
)
def fetch_year_metrics(
    project_id: str,
    year: int,
    season_name: str,
    aoi_geojson_str: str,
    fallback_bounds: tuple,
    aq_param: str = "NO₂",
    filter_by: str = "Season",
    month_name: str = "Jan",
) -> dict:

    init_gee(project_id)

    aoi = _aoi_geometry(
        aoi_geojson_str,
        list(fallback_bounds) if fallback_bounds else None,
    )

    sd, ed = _date_window(year, filter_by, month_name, season_name)

    built_img, lulc, lulc_vis = _builtup_gee_for_year(aoi, year, sd, ed)
    lulc_url = _tile_url(lulc, lulc_vis)

    grp = (
        ee.Image.pixelArea()
        .addBands(lulc.rename("cls"))
        .reduceRegion(
            reducer=ee.Reducer.sum().group(
                groupField=1,
                groupName="cls",
            ),
            geometry=aoi,
            scale=30,
            crs="EPSG:32637",
            maxPixels=1e9,
        )
        .getInfo()
    )

    by_cls = {
        int(g["cls"]): float(g["sum"]) / 1e6
        for g in (
            grp.get("groups", [])
            if isinstance(grp, dict)
            else []
        )
    }

    lst_c = _landsat_lst_c(aoi, sd, ed, year)

    lst_url = _tile_url(
        lst_c,
        {
            "min": 16,
            "max": 38,
            "palette": [
                "#2563EB",
                "#22C55E",
                "#FACC15",
                "#F97316",
                "#DC2626",
            ],
        },
    )

    lst_stats = (
        lst_c.reduceRegion(
            reducer=ee.Reducer.mean().combine(
                ee.Reducer.percentile([10, 90]),
                "",
                True,
            ),
            geometry=aoi,
            scale=60,
            crs="EPSG:32637",
            maxPixels=1e9,
        ).getInfo()
        or {}
    )

    mean_lst = lst_stats.get("LST_mean")

    non_urb_lst = (
        lst_c.updateMask(lulc.neq(6))
        .reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=aoi,
            scale=60,
            crs="EPSG:32637",
            maxPixels=1e9,
        )
        .getInfo()
        or {}
    ).get("LST")

    uhi_img = lst_c.subtract(
        ee.Number(
            non_urb_lst
            if non_urb_lst is not None
            else (mean_lst or 24.0)
        )
    ).rename("UHI").clip(aoi)

    uhi_url = _tile_url(
        uhi_img,
        {
            "min": -4,
            "max": 6,
            "palette": [
                "#0284C7",
                "#38BDF8",
                "#FDE047",
                "#F97316",
                "#DC2626",
            ],
        },
    )

    uhi_val = (
        float(mean_lst) - float(non_urb_lst)
        if (
            mean_lst is not None
            and non_urb_lst is not None
        )
        else None
    )

    aq_url, mean_aq = _aq_gee_layer(aoi, sd, ed, year, aq_param)

    built_km2 = by_cls.get(6, 0.0)
    if built_km2 == 0.0:
        b_area = (
            ee.Image.pixelArea()
            .updateMask(built_img.gt(0))
            .reduceRegion(
                reducer=ee.Reducer.sum(),
                geometry=aoi,
                scale=30,
                crs="EPSG:32637",
                maxPixels=1e9,
            )
            .getInfo()
            or {}
        ).get("area")
        if b_area is not None:
            built_km2 = float(b_area) / 1e6

    return {
        "year": year,
        "season": season_name,
        "built_km2": built_km2,
        "forest_km2": by_cls.get(1, 0.0),
        "crop_km2": by_cls.get(4, 0.0),
        "grass_shrub_km2": (
            by_cls.get(2, 0.0)
            + by_cls.get(5, 0.0)
        ),
        "bare_km2": by_cls.get(7, 0.0),
        "mean_lst": (
            float(mean_lst)
            if mean_lst is not None
            else None
        ),
        "uhi_val": (
            float(uhi_val)
            if uhi_val is not None
            else None
        ),
        "mean_no2": mean_aq,
        "lulc_url": lulc_url,
        "lst_url": lst_url,
        "uhi_url": uhi_url,
        "aq_url": aq_url,
    }


@st.cache_data(
    ttl=1800,
    show_spinner="Computing LULC urban expansion (2015–Present)...",
)
def fetch_lulc_expansion_2015_now(
    project_id: str,
    end_year: int,
    season_name: str,
    aoi_geojson_str: str,
    fallback_bounds: tuple,
) -> dict:
    """Compute LULC urban expansion from 2015 to end_year (now) safely."""
    init_gee(project_id)

    aoi = _aoi_geometry(
        aoi_geojson_str,
        list(fallback_bounds) if fallback_bounds else None,
    )

    d0, d1 = SEASONS.get(season_name, ("01-01", "12-31"))
    b_2015, _, _ = _builtup_gee_for_year(aoi, 2015, "2015-06-27", "2015-12-31")
    b_now, _, _ = _builtup_gee_for_year(aoi, end_year, f"{end_year}-{d0}", f"{end_year}-{d1}")

    exp_zone = (
        ee.Image(0)
        .where(b_2015.gt(0), 1)
        .where(b_now.gt(0).And(b_2015.eq(0)), 2)
        .rename("expansion")
        .clip(aoi)
    )

    exp_url = _tile_url(
        exp_zone,
        {
            "min": 0,
            "max": 2,
            "palette": ["#E2E8F0", "#2878A5", "#DC2626"],
        },
    )

    area_grp = (
        ee.Image.pixelArea()
        .addBands(exp_zone)
        .reduceRegion(
            reducer=ee.Reducer.sum().group(groupField=1, groupName="zone"),
            geometry=aoi,
            scale=30,
            crs="EPSG:32637",
            maxPixels=1e9,
        )
        .getInfo()
    )

    zone_km2 = {
        int(g["zone"]): float(g["sum"]) / 1e6
        for g in (area_grp.get("groups", []) if isinstance(area_grp, dict) else [])
    }

    built_2015 = zone_km2.get(1, 0.0)
    expanded_km2 = zone_km2.get(2, 0.0)
    built_now = built_2015 + expanded_km2

    sample_years = sorted(set([2015, 2017, 2019, 2021, 2023, 2025, end_year]))
    sample_years = [y for y in sample_years if 2015 <= y <= end_year]

    rows = []
    for yr in sample_years:
        sd_y = "2015-06-27" if yr == 2015 else f"{yr}-{d0}"
        ed_y = "2015-12-31" if yr == 2015 else f"{yr}-{d1}"
        b_yr, _, _ = _builtup_gee_for_year(aoi, yr, sd_y, ed_y)
        yr_area = (
            ee.Image.pixelArea()
            .updateMask(b_yr.gt(0))
            .reduceRegion(
                reducer=ee.Reducer.sum(),
                geometry=aoi,
                scale=60,
                crs="EPSG:32637",
                maxPixels=1e9,
            )
            .getInfo()
            or {}
        ).get("area")
        rows.append({
            "Year": yr,
            "Built-up Area (km²)": round(float(yr_area) / 1e6, 2) if yr_area is not None else 0.0,
        })

    return {
        "start_year": 2015,
        "end_year": end_year,
        "built_2015": built_2015,
        "built_now": built_now,
        "expanded_km2": expanded_km2,
        "exp_url": exp_url,
        "series_df": pd.DataFrame(rows),
    }


@st.cache_data(
    ttl=1800,
    show_spinner="Fetching seasonal Air Quality...",
)
def fetch_seasonal_aq(
    project_id: str,
    year: int,
    aoi_geojson_str: str,
    fallback_bounds: tuple,
    aq_param: str = "NO₂",
) -> pd.DataFrame:

    init_gee(project_id)

    aoi = _aoi_geometry(
        aoi_geojson_str,
        list(fallback_bounds) if fallback_bounds else None,
    )

    unit = AQ_PARAMETERS.get(aq_param, AQ_PARAMETERS["NO₂"])["unit"]
    col_name = f"{aq_param} ({unit})"
    rows = []

    for s_name, (d0, d1) in SEASONS.items():
        _, val = _aq_gee_layer(aoi, f"{year}-{d0}", f"{year}-{d1}", year, aq_param)
        rows.append({
            "Season": s_name,
            col_name: (
                round(float(val), 2)
                if val is not None
                else np.nan
            ),
        })

    return pd.DataFrame(rows)


@st.cache_data(
    ttl=1800,
    show_spinner="Fetching seasonal LST & UHI...",
)
def fetch_seasonal_thermal(
    project_id: str,
    year: int,
    aoi_geojson_str: str,
    fallback_bounds: tuple,
) -> pd.DataFrame:

    init_gee(project_id)

    aoi = _aoi_geometry(
        aoi_geojson_str,
        list(fallback_bounds) if fallback_bounds else None,
    )

    _, lulc, _ = _builtup_gee_for_year(aoi, year, f"{year}-01-01", f"{year}-12-31")
    rows = []

    for s_name, (d0, d1) in SEASONS.items():
        lst_c = _landsat_lst_c(aoi, f"{year}-{d0}", f"{year}-{d1}", year)
        mean_lst = (
            lst_c.reduceRegion(ee.Reducer.mean(), aoi, 90, "EPSG:32637", maxPixels=1e9).getInfo() or {}
        ).get("LST")
        non_urb = (
            lst_c.updateMask(lulc.neq(6)).reduceRegion(ee.Reducer.mean(), aoi, 90, "EPSG:32637", maxPixels=1e9).getInfo() or {}
        ).get("LST")
        uhi_v = (float(mean_lst) - float(non_urb)) if (mean_lst is not None and non_urb is not None) else np.nan
        rows.append({
            "Season": s_name,
            "Mean LST (°C)": round(float(mean_lst), 2) if mean_lst is not None else np.nan,
            "UHI Anomaly (°C)": round(float(uhi_v), 2) if not np.isnan(uhi_v) else np.nan,
        })

    return pd.DataFrame(rows)


@st.cache_data(
    ttl=1800,
    show_spinner="Fetching monthly Air Quality, LST & UHI...",
)
def fetch_monthly_series(
    project_id: str,
    year: int,
    aoi_geojson_str: str,
    fallback_bounds: tuple,
    aq_param: str = "NO₂",
) -> pd.DataFrame:

    init_gee(project_id)

    aoi = _aoi_geometry(
        aoi_geojson_str,
        list(fallback_bounds) if fallback_bounds else None,
    )

    unit = AQ_PARAMETERS.get(aq_param, AQ_PARAMETERS["NO₂"])["unit"]
    aq_col = f"{aq_param} ({unit})"
    _, lulc, _ = _builtup_gee_for_year(aoi, year, f"{year}-01-01", f"{year}-12-31")
    rows = []

    for m_idx, m_label in enumerate(
        MONTH_NAMES,
        start=1,
    ):

        m_str = f"{m_idx:02d}"

        last_day = (
            28 if m_idx == 2
            else 30 if m_idx in (4, 6, 9, 11)
            else 31
        )

        sd = f"{year}-{m_str}-01"
        ed = f"{year}-{m_str}-{last_day:02d}"

        _, aq_v = _aq_gee_layer(aoi, sd, ed, year, aq_param)

        lst_img = _landsat_lst_c(aoi, sd, ed, year)
        lr = (
            lst_img.reduceRegion(
                ee.Reducer.mean(),
                aoi,
                90,
                "EPSG:32637",
                maxPixels=1e9,
            ).getInfo()
            or {}
        )
        lst_v = lr.get("LST")

        non_urb = (
            lst_img.updateMask(lulc.neq(6))
            .reduceRegion(ee.Reducer.mean(), aoi, 90, "EPSG:32637", maxPixels=1e9)
            .getInfo()
            or {}
        ).get("LST")
        uhi_v = (float(lst_v) - float(non_urb)) if (lst_v is not None and non_urb is not None) else np.nan

        rows.append({
            "Month": m_label,
            aq_col: (
                round(float(aq_v), 2)
                if aq_v is not None
                else np.nan
            ),
            "Mean LST (°C)": (
                round(float(lst_v), 2)
                if lst_v is not None
                else np.nan
            ),
            "UHI Anomaly (°C)": (
                round(float(uhi_v), 2)
                if not np.isnan(uhi_v)
                else np.nan
            ),
        })

    return pd.DataFrame(rows)


@st.cache_data(
    ttl=1800,
    show_spinner="Loading yearly Addis Ababa series (2018–2025)...",
)
def fetch_yearly_series(
    project_id: str,
    season_name: str,
    aoi_geojson_str: str,
    fallback_bounds: tuple,
    aq_param: str = "NO₂",
) -> pd.DataFrame:

    unit = AQ_PARAMETERS.get(aq_param, AQ_PARAMETERS["NO₂"])["unit"]
    rows = []

    for yr in range(2018, 2026):

        d = fetch_year_metrics(
            project_id,
            yr,
            season_name,
            aoi_geojson_str,
            fallback_bounds,
            aq_param,
        )

        rows.append({
            "Year": yr,
            "Urban Expansion (Built-up km²)": d["built_km2"],
            "UHI Anomaly (°C)": d["uhi_val"],
            "Land Surface Temp (°C)": d["mean_lst"],
            f"Air Quality / {aq_param} ({unit})": d["mean_no2"],
            "Trees / Forest (km²)": d["forest_km2"],
            "Crops (km²)": d["crop_km2"],
            "Grass / Shrub (km²)": d["grass_shrub_km2"],
            "Bare Ground (km²)": d["bare_km2"],
        })

    return pd.DataFrame(rows)


LULC_CLASS_NAMES = {
    0: "Water",
    1: "Trees / Forest",
    2: "Grass",
    3: "Flooded Vegetation",
    4: "Crops",
    5: "Shrub / Scrub",
    6: "Built-up",
    7: "Bare Ground",
    8: "Snow / Ice",
}


def _mean_img_fb(name, band, aoi, sd, ed, fb_sd, fb_ed, new_name):
    """Mean image of a collection for [sd, ed]; falls back to a wider window server-side."""
    prim = ee.ImageCollection(name).filterBounds(aoi).filterDate(sd, ed).select(band)
    fb = ee.ImageCollection(name).filterBounds(aoi).filterDate(fb_sd, fb_ed).select(band)
    return (
        ee.Image(ee.Algorithms.If(prim.size().gt(0), prim.mean(), fb.mean()))
        .select([0])
        .rename(new_name)
    )


@st.cache_data(
    ttl=1800,
    show_spinner="Reading every parameter at the clicked point (2018–2025)...",
)
def fetch_point_series(
    project_id: str,
    lat: float,
    lon: float,
    season_name: str,
    aoi_geojson_str: str,
    fallback_bounds: tuple,
) -> pd.DataFrame:
    """Value of every parameter at one clicked location, for each year 2018-2025."""
    init_gee(project_id)

    aoi = _aoi_geometry(
        aoi_geojson_str,
        list(fallback_bounds) if fallback_bounds else None,
    )
    pt = ee.Geometry.Point([float(lon), float(lat)])

    ref_nonurban = {}
    try:
        ref = fetch_yearly_series(project_id, season_name, aoi_geojson_str, fallback_bounds, "NO₂")
        for _, r in ref.iterrows():
            lv, uv = r["Land Surface Temp (°C)"], r["UHI Anomaly (°C)"]
            if lv is not None and uv is not None and not pd.isna(lv) and not pd.isna(uv):
                ref_nonurban[int(r["Year"])] = float(lv) - float(uv)
    except Exception:
        pass

    d0, d1 = SEASONS.get(season_name, ("01-01", "12-31"))
    cols = {p: f"{p} ({AQ_PARAMETERS[p]['unit']})" for p in AQ_PARAMETERS}
    rows = []

    for yr in range(2018, 2026):
        row = {"Year": yr}
        try:
            sd, ed = f"{yr}-{d0}", f"{yr}-{d1}"
            fb_sd = f"{max(2018, yr - 1)}-01-01"
            fb_ed = f"{min(CURRENT_YEAR, yr + 1)}-12-31"

            no2 = _mean_img_fb("COPERNICUS/S5P/OFFL/L3_NO2", "tropospheric_NO2_column_number_density", aoi, sd, ed, fb_sd, fb_ed, "NO2").multiply(1e6)
            so2 = _mean_img_fb("COPERNICUS/S5P/OFFL/L3_SO2", "SO2_column_number_density", aoi, sd, ed, fb_sd, fb_ed, "SO2").multiply(1e3)
            o3 = _mean_img_fb("COPERNICUS/S5P/OFFL/L3_O3", "O3_column_number_density", aoi, sd, ed, fb_sd, fb_ed, "O3")

            ghap = (
                ee.ImageCollection("projects/sat-io/open-datasets/GHAP/GHAP_M1K_PM25")
                .filterBounds(aoi)
                .filterDate(sd, ed)
            )
            aer = (
                _mean_img_fb("COPERNICUS/S5P/OFFL/L3_AER_AI", "absorbing_aerosol_index", aoi, sd, ed, fb_sd, fb_ed, "AER")
                .max(0.0)
                .multiply(18.0)
                .add(12.0)
            )
            pm25 = ee.Image(
                ee.Algorithms.If(ghap.size().gt(0), ghap.mean().select([0]).multiply(0.1), aer)
            ).rename("PM25")
            pm10 = pm25.multiply(1.75).rename("PM10")

            lst = _landsat_lst_c(aoi, sd, ed, yr)
            _, lulc, _ = _builtup_gee_for_year(aoi, yr, sd, ed)
            lulc_b = lulc.select([0]).rename("LULC")

            vals = (
                ee.Image.cat([no2, so2, o3, pm25, pm10, lst, lulc_b])
                .reduceRegion(
                    reducer=ee.Reducer.first(),
                    geometry=pt,
                    scale=30,
                    crs="EPSG:32637",
                    maxPixels=1e6,
                )
                .getInfo()
                or {}
            )

            def _g(k):
                v = vals.get(k)
                return float(v) if v is not None else np.nan

            row[cols["NO₂"]] = _g("NO2")
            row[cols["SO₂"]] = _g("SO2")
            row[cols["O₃"]] = _g("O3")
            row[cols["PM2.5"]] = _g("PM25")
            row[cols["PM10"]] = _g("PM10")
            row["LST (°C)"] = _g("LST")
            nu = ref_nonurban.get(yr)
            row["UHI (°C)"] = (
                row["LST (°C)"] - nu
                if (nu is not None and not np.isnan(row["LST (°C)"]))
                else np.nan
            )
            cls = _g("LULC")
            row["LULC code"] = cls
            row["LULC class"] = (
                LULC_CLASS_NAMES.get(int(round(cls)), "Unknown") if not np.isnan(cls) else "No data"
            )
            row["Built-up (1 = yes)"] = (
                1.0 if (not np.isnan(cls) and int(round(cls)) == 6) else 0.0
            ) if not np.isnan(cls) else np.nan
        except Exception:
            pass
        rows.append(row)

    return pd.DataFrame(rows)


# =========================================================================== #
# AOI LOADER — now uses the exact Addis_Ababa.shp
# =========================================================================== #

class _SimpleAOISummary:
    """Drop-in replacement for AOIManager().summarise() return value."""
    def __init__(self, area_km2: float, centroid: List[float]):
        self.area_km2 = area_km2
        self.centroid = centroid


@st.cache_resource(show_spinner=False)
def load_aoi_resource(aoi_path, _config):
    """
    Load AOI from the exact Addis_Ababa.shp file first. Falls back to AOIManager
    only if the shapefile truly cannot be read.
    """
    aoi_geojson, aoi_bounds, centroid, area_km2 = _load_boundary_geojson()

    if aoi_geojson is not None:
        summary = _SimpleAOISummary(
            area_km2=(area_km2 if area_km2 and not np.isnan(area_km2) else 0.0),
            centroid=centroid,
        )
        return summary, aoi_geojson, aoi_bounds, centroid

    # Fallback to the original loader (only if the shapefile is missing)
    aoi_obj = AOIManager(aoi_path, _config).load()
    aoi_summary = aoi_obj.summarise()
    aoi_gdf = (
        aoi_obj.gdf[["geometry"]]
        .to_crs("EPSG:4326")
        .dissolve()
    )
    aoi_gdf["geometry"] = aoi_gdf["geometry"].buffer(0)
    aoi_geojson = json.loads(aoi_gdf.to_json(default=str))
    minx, miny, maxx, maxy = aoi_gdf.total_bounds
    aoi_bounds = [[miny, minx], [maxy, maxx]]
    raw_c = aoi_summary.centroid
    centroid = (
        [raw_c[1], raw_c[0]]
        if raw_c[0] > 20 and raw_c[1] < 20
        else [raw_c[0], raw_c[1]]
    )
    return aoi_summary, aoi_geojson, aoi_bounds, centroid


def aq_legend_items(param: str):
    """Legend rows (colour, value range) for one air-quality parameter."""
    cfg = AQ_PARAMETERS.get(param, AQ_PARAMETERS["NO₂"])
    colors = ["#0284C7", "#16A34A", "#FACC15", "#F97316", "#DC2626"]
    lo, hi = float(cfg["min"]), float(cfg["max"])
    step = (hi - lo) / 5.0
    dec = 3 if hi < 1 else 2 if hi < 10 else 0
    e = [lo + step * k for k in range(1, 5)]
    f = lambda v: f"{v:.{dec}f}"
    labels = [
        f"≤ {f(e[0])}",
        f"{f(e[0])} – {f(e[1])}",
        f"{f(e[1])} – {f(e[2])}",
        f"{f(e[2])} – {f(e[3])}",
        f"≥ {f(e[3])}",
    ]
    return list(zip(colors, labels))


def _add_map_legend(
    m: folium.Map,
    legend_key: str,
    custom_title: Optional[str] = None,
    custom_items: Optional[list] = None,
):
    cfg = MAP_LEGENDS.get(legend_key)
    if not cfg:
        return
    title = custom_title or cfg["title"]
    rows_html = "".join(
        f'<div style="display:flex;align-items:center;gap:6px;margin:2px 0;font-size:11px;color:#263F4D;">'
        f'<span style="display:inline-block;width:12px;height:12px;border-radius:2px;background:{col};border:1px solid rgba(38,63,77,0.25);flex-shrink:0;"></span>'
        f'<span>{lbl}</span></div>'
        for col, lbl in (custom_items or cfg["items"])
    )
    html = (
        f'<div style="position:fixed;bottom:34px;left:12px;z-index:9999;'
        f'background:rgba(255,255,255,0.95);border:1px solid #E1E8ED;border-radius:6px;'
        f'padding:7px 10px;box-shadow:0 1px 4px rgba(38,63,77,0.12);font-family:Inter,Segoe UI,sans-serif;">'
        f'<div style="font-size:11px;font-weight:700;color:#263F4D;margin-bottom:4px;">{title}</div>'
        f'{rows_html}</div>'
    )
    m.get_root().html.add_child(folium.Element(html))


def make_folium_map(
    aoi_geojson: Optional[dict],
    aoi_bounds: Optional[list],
    centroid: List[float],
    basemap: str,
    opacity: float,
    tile_url: Optional[str],
    layer_name: str,
    show_aoi: bool = True,
    legend_key: Optional[str] = None,
    legend_title: Optional[str] = None,
    legend_items: Optional[list] = None,
):

    c_lat, c_lon = centroid[0], centroid[1]

    if c_lat > 20 and c_lon < 20:
        c_lat, c_lon = c_lon, c_lat

    m = folium.Map(
        location=[c_lat, c_lon],
        zoom_start=11,
        control_scale=True,
    )

    if "Satellite" in basemap:

        folium.TileLayer(
            "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            attr="Esri",
            name="Basemap Satellite",
        ).add_to(m)

    else:

        folium.TileLayer(
            "openstreetmap",
            name="OpenStreetMap",
        ).add_to(m)

    if tile_url:

        folium.TileLayer(
            tiles=tile_url,
            attr="Google Earth Engine",
            name=layer_name,
            opacity=opacity,
            overlay=True,
        ).add_to(m)

    if show_aoi and aoi_geojson:

        folium.GeoJson(
            aoi_geojson,
            name="Addis Ababa",
            style_function=lambda _: {
                "fillColor": "none",
                "color": "#16877F",
                "weight": 2.6,
                "fillOpacity": 0.0,
            },
        ).add_to(m)

    if aoi_bounds:
        m.fit_bounds(aoi_bounds)

    if legend_key:
        _add_map_legend(m, legend_key, legend_title, legend_items)

    folium.LayerControl().add_to(m)

    return m


def show_map(
    m,
    height: int = 430,
    key: str = "map",
    point_key: Optional[str] = None,
):
    """
    Render a folium map. When point_key is given, the last clicked location is
    stored in st.session_state[point_key] as (lat, lon) and marked on the map.
    """

    if HAS_ST_FOLIUM:

        kwargs = dict(width="100%", height=height, key=key)

        if point_key:
            kwargs["returned_objects"] = ["last_clicked"]
            pt = st.session_state.get(point_key)
            if pt:
                fg = folium.FeatureGroup(name="Selected point")
                fg.add_child(
                    folium.Marker(
                        location=[pt[0], pt[1]],
                        tooltip=f"{pt[0]:.4f}, {pt[1]:.4f}",
                        icon=folium.Icon(color="red", icon="info-sign"),
                    )
                )
                kwargs["feature_group_to_add"] = fg

        try:
            res = st_folium(m, **kwargs)
        except TypeError:
            res = st_folium(m, width="100%", height=height, key=key)

        if point_key and isinstance(res, dict):
            lc = res.get("last_clicked")
            if lc and lc.get("lat") is not None and lc.get("lng") is not None:
                new_pt = (round(float(lc["lat"]), 5), round(float(lc["lng"]), 5))
                if st.session_state.get(point_key) != new_pt:
                    st.session_state[point_key] = new_pt
                    st.rerun()

        return res

    st.components.v1.html(
        m._repr_html_(),
        height=height,
    )

    return None


@st.cache_resource(show_spinner=False)
def _aoi_shapely(aoi_geojson_str: str):
    from shapely.geometry import shape
    from shapely.ops import unary_union

    gj = json.loads(aoi_geojson_str)
    feats = gj.get("features", [gj]) if isinstance(gj, dict) else []
    return unary_union(
        [shape(f["geometry"] if "geometry" in f else f) for f in feats]
    ).buffer(0)


def _point_in_aoi(lat: float, lon: float) -> bool:
    try:
        from shapely.geometry import Point

        return bool(_aoi_shapely(AOI_GEOJSON_STR).contains(Point(lon, lat)))
    except Exception:
        return True


def fmt_v(
    val: Optional[float],
    unit: str = "",
    dec: int = 2,
) -> str:

    if val is None or (
        isinstance(val, float)
        and np.isnan(val)
    ):
        return f"0.00{unit}"

    return f"{val:,.{dec}f}{unit}"


def fmt_d(
    cur: Optional[float],
    base: Optional[float],
    base_yr: int,
    unit: str = "",
    dec: int = 2,
) -> str:

    if cur is None or base is None:
        return f"vs {base_yr}"

    diff = cur - base

    return (
        f"{'+' if diff >= 0 else ''}"
        f"{diff:,.{dec}f}{unit} vs {base_yr}"
    )


# =========================================================================== #
# CONFIGURATION
# =========================================================================== #

_default_root = os.environ.get("URBAN_PROJECT_ROOT")

if not _default_root:

    for cand in (
        Path.cwd(),
        PACKAGE_ROOT,
        PACKAGE_ROOT.parent,
    ):

        if (
            (cand / "config").is_dir()
            or (cand / "outputs").is_dir()
        ):
            _default_root = str(cand)
            break

    else:
        _default_root = str(PACKAGE_ROOT)


CONFIG = Configuration(
    Path(_default_root)
).load_all()

AOI_SUMMARY, AOI_GEOJSON, AOI_BOUNDS, CENTROID = load_aoi_resource(
    CONFIG.get("aoi.path"),
    CONFIG,
)

AOI_GEOJSON_STR = json.dumps(AOI_GEOJSON)

AOI_BOUNDS_TUPLE = (
    (tuple(AOI_BOUNDS[0]), tuple(AOI_BOUNDS[1]))
    if AOI_BOUNDS
    else ()
)


# =========================================================================== #
# STREAMLIT PAGE CONFIGURATION
# =========================================================================== #

st.set_page_config(
    page_title="Addis Ababa Urban Dynamics Platform",
    page_icon="🏙️",
    layout="wide",
    initial_sidebar_state="expanded",
)


if "gee_project" not in st.session_state:
    st.session_state["gee_project"] = DEFAULT_GEE_PROJECT


# =========================================================================== #
# PROFESSIONAL LIGHT UI
# =========================================================================== #


st.markdown(
    """
<style>

:root {
    --header-bg: #EAF2F6;
    --header-border: #D5E2E9;
    --accent: #16877F;
    --accent-hover: #116D67;
    --page-bg: #F5F8FA;
    --surface: #FFFFFF;
    --text: #263F4D;
    --muted: #647786;
    --border: #E1E8ED;
}

.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
.main {
    background: var(--page-bg) !important;
    color: var(--text) !important;
    font-family: "Inter", "Segoe UI", Arial, sans-serif !important;
}

[data-testid="stMainBlockContainer"],
.main .block-container {
    padding-top: 0 !important;
    padding-left: 0 !important;
    padding-right: 0 !important;
    padding-bottom: 2rem !important;
    max-width: 100% !important;
    width: 100% !important;
    margin: 0 !important;
}

[data-testid="stHeader"] {
    background: var(--header-bg) !important;
    border-bottom: 1px solid var(--header-border) !important;
}

[data-testid="stSidebar"] {
    background: #FFFFFF !important;
    border-right: 1px solid var(--border) !important;
}

[data-testid="stSidebar"] > div:first-child {
    background: #FFFFFF !important;
    padding-top: 0 !important;
}

[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
    padding-top: 0 !important;
}

[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
    gap: 0.75rem !important;
}

[data-testid="stSidebarHeader"] {
    background: #FFFFFF !important;
    padding-bottom: 0 !important;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] .stMarkdown {
    color: var(--text) !important;
}

[data-testid="stSidebar"] input,
[data-testid="stSidebar"] [data-baseweb="select"] > div {
    background: #FFFFFF !important;
    color: var(--text) !important;
    border: 1px solid #D5E0E6 !important;
    border-radius: 7px !important;
}

[data-testid="stSidebar"] [data-baseweb="select"] span {
    color: var(--text) !important;
}

.sidebar-brand {
    background: var(--header-bg);
    border-bottom: 1px solid var(--header-border);
    padding: 0.85rem 1.2rem;
    margin: -0.75rem -1rem 0.65rem -1rem;
    display: flex;
    align-items: center;
    gap: 0.7rem;
}

.sidebar-brand-badge {
    width: 34px;
    height: 34px;
    border-radius: 8px;
    background: var(--accent);
    color: #FFFFFF;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.05rem;
    font-weight: 800;
    flex-shrink: 0;
}

.sidebar-brand-title {
    color: var(--text);
    font-size: 0.85rem;
    font-weight: 800;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    line-height: 1.15;
}

.sidebar-brand-sub {
    color: var(--muted);
    font-size: 0.73rem;
    margin-top: 2px;
}

.dash-header {
    background: var(--header-bg);
    border-bottom: 1px solid var(--header-border);
    padding: 3rem 1.75rem 1rem 1.75rem;
    margin-bottom: 1rem;
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 1rem;
}

.dash-header-left {
    display: flex;
    align-items: center;
    gap: 0.85rem;
}

.dash-header-icon {
    width: 44px;
    height: 44px;
    border-radius: 10px;
    background: #FFFFFF;
    border: 1px solid var(--header-border);
    color: var(--accent);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.3rem;
    font-weight: 800;
    flex-shrink: 0;
    box-shadow: 0 1px 2px rgba(38, 63, 77, 0.06);
}

.dash-eyebrow {
    font-size: 0.69rem;
    font-weight: 700;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: var(--accent);
    margin-bottom: 0.15rem;
}

.dash-header h1 {
    margin: 0;
    padding: 0;
    font-size: 1.32rem;
    font-weight: 800;
    color: var(--text);
    line-height: 1.2;
}

.dash-subtitle {
    margin: 0.2rem 0 0 0;
    font-size: 0.8rem;
    color: var(--muted);
}

.dash-meta {
    display: flex;
    align-items: center;
    gap: 0.45rem;
    flex-wrap: wrap;
}

.dash-pill {
    background: #FFFFFF;
    border: 1px solid var(--header-border);
    border-radius: 20px;
    padding: 0.26rem 0.72rem;
    font-size: 0.75rem;
    font-weight: 700;
    color: var(--text);
}

.dash-pill-accent {
    background: var(--accent);
    border: 1px solid var(--accent);
    border-radius: 20px;
    padding: 0.26rem 0.72rem;
    font-size: 0.75rem;
    font-weight: 700;
    color: #FFFFFF;
}

.stTabs {
    padding-left: 1.75rem !important;
    padding-right: 1.75rem !important;
}

.stTabs [data-baseweb="tab-list"] {
    background: var(--surface);
    padding: 0.35rem 0.45rem;
    border-radius: 10px;
    border: 1px solid var(--border);
    gap: 0.3rem;
}

.stTabs [data-baseweb="tab"] {
    border-radius: 7px;
    padding: 0.42rem 0.85rem;
    font-size: 0.83rem;
    font-weight: 700;
    color: var(--muted);
}

.stTabs [aria-selected="true"] {
    background: var(--accent) !important;
    color: #FFFFFF !important;
}

.metric-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-top: 3px solid var(--accent);
    border-radius: 8px;
    padding: 0.75rem 0.9rem;
    margin-bottom: 0.65rem;
}

.metric-label {
    font-size: 0.72rem;
    font-weight: 700;
    color: var(--muted);
    text-transform: uppercase;
}

.metric-value {
    font-size: 1.2rem;
    font-weight: 800;
    color: var(--text);
    margin-top: 0.1rem;
}

.metric-delta {
    font-size: 0.75rem;
    font-weight: 600;
    color: var(--accent);
    margin-top: 0.1rem;
}

</style>
""",
    unsafe_allow_html=True,
)


# =========================================================================== #
# SIDEBAR
# =========================================================================== #

with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="sidebar-brand-badge">🌍</div>
            <div>
                <div class="sidebar-brand-title">URBAN MONITORING</div>
                <div class="sidebar-brand-sub">Addis Ababa · Geospatial Analysis</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.session_state["gee_project"] = st.text_input(
        "GEE Project ID",
        value=st.session_state["gee_project"],
    ).strip()

    gee_ok, gee_msg = init_gee(st.session_state["gee_project"])
    (st.success if gee_ok else st.error)(
        f"{'●' if gee_ok else '✕'} {gee_msg}"
    )

    st.divider()
    year = st.slider("Year", 2018, 2025, 2024)
    base_year = st.selectbox("Baseline Year", [2018, 2019, 2020, 2021], index=0)
    season = st.selectbox("Season", list(SEASONS.keys()), index=0)

    st.divider()
    basemap = st.selectbox("Base Layer", ["Satellite", "OpenStreetMap"], index=0)
    opacity = st.slider("Overlay Opacity", 0.2, 1.0, 0.78, 0.05)
    show_aoi = st.checkbox("Addis Ababa Boundary", True)

    if HAS_ETH_CAL:
        st.divider()
        st.caption(
            f"🇪🇹 {current_ethiopian_year()} E.C. · "
            f"{format_ethiopian_date(datetime.now().year, datetime.now().month, datetime.now().day)}"
        )

    st.divider()
    st.caption(f"AOI: {AOI_SUMMARY.area_km2:,.1f} km² · v{__version__}")

GEE_PROJ = st.session_state["gee_project"]


# =========================================================================== #
# HEADER & NAVIGATION TABS
# =========================================================================== #

st.markdown(
    f"""
    <div class="dash-header">
        <div class="dash-header-left">
            <div class="dash-header-icon">🏙️</div>
            <div>
                <h1>Addis Ababa Urban Dynamics Dashboard</h1>
            </div>
        </div>
        <div class="dash-meta">
            <span class="dash-pill-accent">{year}</span>
            <span class="dash-pill">{season}</span>
            <span class="dash-pill">{AOI_SUMMARY.area_km2:,.1f} km²</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

t_aq, t_uhi, t_lst, t_lulc, t_sbs, t_corr = st.tabs([
    "Air Quality Map",
    "Urban Heat Island Map",
    "Land Surface Temp Map",
    "Land Use Land Cover Map",
    "Side-by-Side Map",
    "Correlation",
])

if not gee_ok:
    st.warning("Run `earthengine authenticate` in terminal or set your GEE Project ID in the sidebar.")
    st.stop()


def render_metric(col, label: str, val: str, delta: str):
    with col:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{val}</div>
                <div class="metric-delta">{delta}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _side_temporal_filters(prefix: str, min_yr: int = 2018):
    filter_by = st.selectbox("Filter By", ["Year", "Month", "Season"], index=0, key=f"{prefix}_fby")
    f_yr = st.slider("Year", min_yr, CURRENT_YEAR, min(max(year, min_yr), CURRENT_YEAR), key=f"{prefix}_yr")
    f_month = MONTH_NAMES[0]
    f_season = season
    if filter_by == "Month":
        f_month = st.selectbox("Month", MONTH_NAMES, index=0, key=f"{prefix}_mo")
    elif filter_by == "Season":
        s_list = list(SEASONS.keys())
        f_season = st.selectbox("Season", s_list, index=s_list.index(season), key=f"{prefix}_se")
    return filter_by, f_yr, f_month, f_season


POINT_NOTES = {
    "NO₂": "Tropospheric NO₂ at this pixel (Sentinel-5P). Higher values usually mean more traffic or combustion nearby.",
    "SO₂": "Sulphur dioxide column at this pixel. It comes mainly from fuel burning and industry.",
    "O₃": "Ozone column at this pixel. It changes slowly and follows regional atmospheric patterns.",
    "PM2.5": "Fine particles (≤2.5 µm) at this pixel. They go deep into the lungs and are the main health concern.",
    "PM10": "Coarse particles (≤10 µm) estimated from PM2.5. They include dust and road particles.",
    "LST": "Land surface temperature at this pixel (Landsat). Built-up and bare ground run hotter than vegetation.",
    "UHI": "This pixel's LST minus the city's non-built-up average. Positive means hotter than the rural baseline.",
    "BUILT": "1 = this pixel is classified as built-up that year, 0 = not built-up. A change from 0 to 1 shows urban expansion here.",
}


def render_point_inspector(point_key: str, season_name: str, sel_year: int, uid: str):
    """Values and graphs for every parameter at the point the user clicked on the map."""
    st.markdown("#### 📍 Point Inspector")
    pt = st.session_state.get(point_key)
    if not pt:
        st.info("Click anywhere on the map above to see the value of every parameter at that point, with a graph for each.")
        return

    lat, lon = pt
    st.caption(f"Selected point: **{lat:.5f}°N, {lon:.5f}°E** · Season: {season_name}")

    if not _point_in_aoi(lat, lon):
        st.warning("This point is outside the Addis Ababa boundary. Click inside the boundary.")
        return

    df = fetch_point_series(
        GEE_PROJ,
        round(lat, 4),
        round(lon, 4),
        season_name,
        AOI_GEOJSON_STR,
        AOI_BOUNDS_TUPLE,
    )

    yr_row = df[df["Year"] == min(max(int(sel_year), 2018), 2025)]
    r = yr_row.iloc[0] if len(yr_row) else None
    sy = min(max(int(sel_year), 2018), 2025)

    aq_cols = {p: f"{p} ({AQ_PARAMETERS[p]['unit']})" for p in AQ_PARAMETERS}

    def _v(col, unit="", dec=2):
        if r is None or col not in r or pd.isna(r[col]):
            return "No data"
        return f"{float(r[col]):,.{dec}f}{unit}"

    cards = [
        ("NO₂", _v(aq_cols["NO₂"], f" {AQ_PARAMETERS['NO₂']['unit']}")),
        ("SO₂", _v(aq_cols["SO₂"], f" {AQ_PARAMETERS['SO₂']['unit']}", 3)),
        ("O₃", _v(aq_cols["O₃"], f" {AQ_PARAMETERS['O₃']['unit']}", 4)),
        ("PM2.5", _v(aq_cols["PM2.5"], f" {AQ_PARAMETERS['PM2.5']['unit']}")),
        ("PM10", _v(aq_cols["PM10"], f" {AQ_PARAMETERS['PM10']['unit']}")),
        ("Land Surface Temp", _v("LST (°C)", " °C")),
        ("UHI Anomaly", _v("UHI (°C)", " °C")),
        ("Land Cover", str(r["LULC class"]) if r is not None and "LULC class" in r else "No data"),
    ]
    for start in (0, 4):
        cs = st.columns(4)
        for c, (lbl, val) in zip(cs, cards[start:start + 4]):
            render_metric(c, f"{lbl} ({sy})", val, "at selected point")

    charts = [
        ("NO₂", aq_cols["NO₂"], AQ_PARAMETERS["NO₂"]["color"], "Line", POINT_NOTES["NO₂"]),
        ("SO₂", aq_cols["SO₂"], AQ_PARAMETERS["SO₂"]["color"], "Line", POINT_NOTES["SO₂"]),
        ("O₃", aq_cols["O₃"], AQ_PARAMETERS["O₃"]["color"], "Line", POINT_NOTES["O₃"]),
        ("PM2.5", aq_cols["PM2.5"], AQ_PARAMETERS["PM2.5"]["color"], "Line", POINT_NOTES["PM2.5"]),
        ("PM10", aq_cols["PM10"], AQ_PARAMETERS["PM10"]["color"], "Line", POINT_NOTES["PM10"]),
        ("Land Surface Temp (°C)", "LST (°C)", "#2878A5", "Line", POINT_NOTES["LST"]),
        ("UHI Anomaly (°C)", "UHI (°C)", "#D97706", "Line", POINT_NOTES["UHI"]),
        ("Built-up Status", "Built-up (1 = yes)", "#DC2626", "Bar", POINT_NOTES["BUILT"]),
    ]
    for start in range(0, len(charts), 2):
        cc = st.columns(2)
        for c, (ttl, col, colr, ctype, note) in zip(cc, charts[start:start + 2]):
            with c:
                st.plotly_chart(
                    make_series_chart(df, "Year", col, ctype, f"{ttl} at selected point (2018–2025)", colr, 260),
                    use_container_width=True,
                    key=f"{uid}_pt_{col}",
                )
                st.caption(note)

    if "LULC class" in df.columns:
        timeline = df[["Year", "LULC class"]].rename(columns={"LULC class": "Land cover class"})
        st.caption("Land cover class at this point each year (change over time shows land-use conversion).")
        st.dataframe(timeline.set_index("Year").T, use_container_width=True)



# 1. AIR QUALITY
with t_aq:
    aq_map_col, aq_side_col = st.columns([1.25, 1])
    with aq_side_col:
        aq_param = st.selectbox(
            "Air Quality Parameter",
            list(AQ_PARAMETERS.keys()),
            index=0,
            key="aq_param_sel",
        )
        aq_fby, aq_yr, aq_mo, aq_se = _side_temporal_filters("aq", min_yr=2018)

    aq_unit = AQ_PARAMETERS[aq_param]["unit"]
    aq_color = AQ_PARAMETERS[aq_param]["color"]
    aq_col = f"{aq_param} ({aq_unit})"

    m_aq_cur = fetch_year_metrics(GEE_PROJ, aq_yr, aq_se, AOI_GEOJSON_STR, AOI_BOUNDS_TUPLE, aq_param, aq_fby, aq_mo)
    m_aq_base = fetch_year_metrics(GEE_PROJ, base_year, aq_se, AOI_GEOJSON_STR, AOI_BOUNDS_TUPLE, aq_param, aq_fby, aq_mo)

    c1, c2 = st.columns(2)
    render_metric(c1, f"Mean {aq_param} ({aq_yr})", fmt_v(m_aq_cur["mean_no2"], f" {aq_unit}"), fmt_d(m_aq_cur["mean_no2"], m_aq_base["mean_no2"], base_year, f" {aq_unit}"))
    render_metric(c2, f"Built-up Area ({aq_yr})", fmt_v(m_aq_cur["built_km2"], " km²"), fmt_d(m_aq_cur["built_km2"], m_aq_base["built_km2"], base_year, " km²"))

    with aq_map_col:
        aq_map_state = show_map(
            make_folium_map(
                AOI_GEOJSON,
                AOI_BOUNDS,
                CENTROID,
                basemap,
                opacity,
                m_aq_cur["aq_url"],
                f"{aq_param} ({aq_yr})",
                show_aoi,
                legend_key="aq",
                legend_title=f"{aq_param} ({aq_unit})",
                legend_items=aq_legend_items(aq_param),
            ),
            height=480,
            key=f"map_aq_{aq_param}_{aq_fby}_{aq_yr}_{aq_mo}_{aq_se}",
            point_key="pt_aq",
        )
    with aq_side_col:
        if aq_fby == "Month":
            df_aq = fetch_monthly_series(GEE_PROJ, aq_yr, AOI_GEOJSON_STR, AOI_BOUNDS_TUPLE, aq_param)
            st.plotly_chart(
                make_series_chart(df_aq, "Month", aq_col, "Bar", f"Monthly {aq_param} ({aq_yr})", aq_color, 330),
                use_container_width=True,
            )
        elif aq_fby == "Season":
            df_aq = fetch_seasonal_aq(GEE_PROJ, aq_yr, AOI_GEOJSON_STR, AOI_BOUNDS_TUPLE, aq_param)
            st.plotly_chart(
                make_series_chart(df_aq, "Season", aq_col, "Bar", f"Seasonal {aq_param} ({aq_yr})", aq_color, 330),
                use_container_width=True,
            )
        else:
            df_aq = fetch_yearly_series(GEE_PROJ, aq_se, AOI_GEOJSON_STR, AOI_BOUNDS_TUPLE, aq_param)
            st.plotly_chart(
                make_series_chart(df_aq, "Year", f"Air Quality / {aq_col}", "Line", f"Yearly {aq_param} (2018–2025)", aq_color, 330),
                use_container_width=True,
            )
        st.caption(
            f"Average {aq_param} over the whole Addis Ababa boundary "
            f"({'by month' if aq_fby == 'Month' else 'by season' if aq_fby == 'Season' else 'by year, 2018–2025'}). "
            "Higher bars/points mean more of this pollutant; compare periods to see seasonal or long-term change."
        )

    render_point_inspector("pt_aq", aq_se, aq_yr, "aq")

# 2. URBAN HEAT ISLAND
with t_uhi:
    uhi_map_col, uhi_side_col = st.columns([1.25, 1])
    with uhi_side_col:
        uhi_fby, uhi_yr, uhi_mo, uhi_se = _side_temporal_filters("uhi", min_yr=2015)

    m_uhi_cur = fetch_year_metrics(GEE_PROJ, uhi_yr, uhi_se, AOI_GEOJSON_STR, AOI_BOUNDS_TUPLE, "NO₂", uhi_fby, uhi_mo)
    m_uhi_base = fetch_year_metrics(GEE_PROJ, base_year, uhi_se, AOI_GEOJSON_STR, AOI_BOUNDS_TUPLE, "NO₂", uhi_fby, uhi_mo)

    c1, c2 = st.columns(2)
    render_metric(c1, f"UHI Thermal Excess ({uhi_yr})", fmt_v(m_uhi_cur["uhi_val"], " °C"), fmt_d(m_uhi_cur["uhi_val"], m_uhi_base["uhi_val"], base_year, " °C"))
    render_metric(c2, f"Mean LST ({uhi_yr})", fmt_v(m_uhi_cur["mean_lst"], " °C"), fmt_d(m_uhi_cur["mean_lst"], m_uhi_base["mean_lst"], base_year, " °C"))

    with uhi_map_col:
        uhi_map_state = show_map(
            make_folium_map(
                AOI_GEOJSON,
                AOI_BOUNDS,
                CENTROID,
                basemap,
                opacity,
                m_uhi_cur["uhi_url"],
                f"UHI ({uhi_yr})",
                show_aoi,
                legend_key="uhi",
            ),
            height=480,
            key=f"map_uhi_{uhi_fby}_{uhi_yr}_{uhi_mo}_{uhi_se}",
            point_key="pt_uhi",
        )
    with uhi_side_col:
        if uhi_fby == "Month":
            df_uhi = fetch_monthly_series(GEE_PROJ, uhi_yr, AOI_GEOJSON_STR, AOI_BOUNDS_TUPLE)
            st.plotly_chart(
                make_series_chart(df_uhi, "Month", "UHI Anomaly (°C)", "Bar", f"Monthly UHI ({uhi_yr})", "#D97706", 350),
                use_container_width=True,
            )
        elif uhi_fby == "Season":
            df_uhi = fetch_seasonal_thermal(GEE_PROJ, uhi_yr, AOI_GEOJSON_STR, AOI_BOUNDS_TUPLE)
            st.plotly_chart(
                make_series_chart(df_uhi, "Season", "UHI Anomaly (°C)", "Bar", f"Seasonal UHI ({uhi_yr})", "#D97706", 350),
                use_container_width=True,
            )
        else:
            df_uhi = fetch_yearly_series(GEE_PROJ, uhi_se, AOI_GEOJSON_STR, AOI_BOUNDS_TUPLE)
            st.plotly_chart(
                make_series_chart(df_uhi, "Year", "UHI Anomaly (°C)", "Line", "Yearly UHI (2018–2025)", "#D97706", 350),
                use_container_width=True,
            )
        st.caption(
            "Urban Heat Island anomaly: city-wide mean land surface temperature minus the mean of non-built-up land. "
            "Positive values mean built-up areas are hotter than their surroundings."
        )

    render_point_inspector("pt_uhi", uhi_se, uhi_yr, "uhi")

# 3. LAND SURFACE TEMPERATURE
with t_lst:
    lst_map_col, lst_side_col = st.columns([1.25, 1])
    with lst_side_col:
        lst_fby, lst_yr, lst_mo, lst_se = _side_temporal_filters("lst", min_yr=2015)

    m_lst_cur = fetch_year_metrics(GEE_PROJ, lst_yr, lst_se, AOI_GEOJSON_STR, AOI_BOUNDS_TUPLE, "NO₂", lst_fby, lst_mo)
    m_lst_base = fetch_year_metrics(GEE_PROJ, base_year, lst_se, AOI_GEOJSON_STR, AOI_BOUNDS_TUPLE, "NO₂", lst_fby, lst_mo)

    c1, c2 = st.columns(2)
    render_metric(c1, f"Mean Land Surface Temp ({lst_yr})", fmt_v(m_lst_cur["mean_lst"], " °C"), fmt_d(m_lst_cur["mean_lst"], m_lst_base["mean_lst"], base_year, " °C"))
    render_metric(c2, f"UHI Excess ({lst_yr})", fmt_v(m_lst_cur["uhi_val"], " °C"), fmt_d(m_lst_cur["uhi_val"], m_lst_base["uhi_val"], base_year, " °C"))

    with lst_map_col:
        lst_map_state = show_map(
            make_folium_map(
                AOI_GEOJSON,
                AOI_BOUNDS,
                CENTROID,
                basemap,
                opacity,
                m_lst_cur["lst_url"],
                f"LST ({lst_yr})",
                show_aoi,
                legend_key="lst",
            ),
            height=480,
            key=f"map_lst_{lst_fby}_{lst_yr}_{lst_mo}_{lst_se}",
            point_key="pt_lst",
        )
    with lst_side_col:
        if lst_fby == "Month":
            df_lst = fetch_monthly_series(GEE_PROJ, lst_yr, AOI_GEOJSON_STR, AOI_BOUNDS_TUPLE)
            st.plotly_chart(
                make_series_chart(df_lst, "Month", "Mean LST (°C)", "Bar", f"Monthly LST ({lst_yr})", "#2878A5", 350),
                use_container_width=True,
            )
        elif lst_fby == "Season":
            df_lst = fetch_seasonal_thermal(GEE_PROJ, lst_yr, AOI_GEOJSON_STR, AOI_BOUNDS_TUPLE)
            st.plotly_chart(
                make_series_chart(df_lst, "Season", "Mean LST (°C)", "Bar", f"Seasonal LST ({lst_yr})", "#2878A5", 350),
                use_container_width=True,
            )
        else:
            df_lst = fetch_yearly_series(GEE_PROJ, lst_se, AOI_GEOJSON_STR, AOI_BOUNDS_TUPLE)
            st.plotly_chart(
                make_series_chart(df_lst, "Year", "Land Surface Temp (°C)", "Line", "Yearly LST (2018–2025)", "#2878A5", 350),
                use_container_width=True,
            )
        st.caption(
            "Mean land surface temperature (°C) from Landsat thermal bands over the Addis Ababa boundary. "
            "Rising values over time point to warming of the urban surface."
        )

    render_point_inspector("pt_lst", lst_se, lst_yr, "lst")

# 4. LAND USE LAND COVER & URBAN EXPANSION (2015–NOW)
with t_lulc:
    lulc_map_col, lulc_side_col = st.columns([1.25, 1])
    with lulc_side_col:
        lu_fby, lu_yr, lu_mo, lu_se = _side_temporal_filters("lulc", min_yr=2015)

    m_lu_cur = fetch_year_metrics(GEE_PROJ, lu_yr, lu_se, AOI_GEOJSON_STR, AOI_BOUNDS_TUPLE, "NO₂", lu_fby, lu_mo)
    m_lu_base = fetch_year_metrics(GEE_PROJ, base_year, lu_se, AOI_GEOJSON_STR, AOI_BOUNDS_TUPLE, "NO₂", lu_fby, lu_mo)

    c1, c2 = st.columns(2)
    render_metric(c1, f"Built-up Area ({lu_yr})", fmt_v(m_lu_cur["built_km2"], " km²"), fmt_d(m_lu_cur["built_km2"], m_lu_base["built_km2"], base_year, " km²"))
    render_metric(c2, f"Trees / Forest ({lu_yr})", fmt_v(m_lu_cur["forest_km2"], " km²"), fmt_d(m_lu_cur["forest_km2"], m_lu_base["forest_km2"], base_year, " km²"))

    with lulc_map_col:
        lulc_map_state = show_map(
            make_folium_map(
                AOI_GEOJSON,
                AOI_BOUNDS,
                CENTROID,
                basemap,
                opacity,
                m_lu_cur["lulc_url"],
                f"LULC ({lu_yr})",
                show_aoi,
                legend_key="lulc",
            ),
            height=480,
            key=f"map_lulc_{lu_fby}_{lu_yr}_{lu_mo}_{lu_se}",
            point_key="pt_lulc",
        )
    with lulc_side_col:
        cls_df = pd.DataFrame({
            "Class": ["Built-up", "Trees / Forest", "Crops", "Grass / Shrub", "Bare Ground"],
            "Area (km²)": [
                round(m_lu_cur["built_km2"], 2),
                round(m_lu_cur["forest_km2"], 2),
                round(m_lu_cur["crop_km2"], 2),
                round(m_lu_cur["grass_shrub_km2"], 2),
                round(m_lu_cur["bare_km2"], 2),
            ],
        })
        st.plotly_chart(
            make_series_chart(cls_df, "Class", "Area (km²)", "Bar", f"LULC Area ({lu_yr})", "#16877F", 350),
            use_container_width=True,
        )
        st.caption(
            "Area of each land-cover class inside the boundary (Dynamic World). "
            "Built-up growing while trees and crops shrink indicates urban sprawl."
        )

    render_point_inspector("pt_lulc", lu_se, lu_yr, "lulc")

    st.divider()
    exp_2015_res = fetch_lulc_expansion_2015_now(
        GEE_PROJ,
        CURRENT_YEAR,
        lu_se,
        AOI_GEOJSON_STR,
        AOI_BOUNDS_TUPLE,
    )
    e1, e2, e3 = st.columns(3)
    render_metric(e1, "Built-up (2015)", fmt_v(exp_2015_res["built_2015"], " km²"), "2015")
    render_metric(e2, f"Built-up ({CURRENT_YEAR})", fmt_v(exp_2015_res["built_now"], " km²"), "Now")
    render_metric(e3, f"Expansion (2015–{CURRENT_YEAR})", fmt_v(exp_2015_res["expanded_km2"], " km²"), "2015–Now")

    exp_map_col, exp_graph_col = st.columns([1.25, 1])
    with exp_map_col:
        exp_map_state = show_map(
            make_folium_map(
                AOI_GEOJSON,
                AOI_BOUNDS,
                CENTROID,
                basemap,
                opacity,
                exp_2015_res["exp_url"],
                f"Urban Expansion 2015–{CURRENT_YEAR}",
                show_aoi,
                legend_key="expansion",
            ),
            height=430,
            key=f"map_exp_2015_now_{lu_se}",
            point_key="pt_exp",
        )
    with exp_graph_col:
        st.plotly_chart(
            make_series_chart(
                exp_2015_res["series_df"],
                "Year",
                "Built-up Area (km²)",
                "Area",
                f"Urban Expansion (2015–{CURRENT_YEAR})",
                "#16877F",
                430,
            ),
            use_container_width=True,
        )
        st.caption(
            "Built-up area (km²) for sample years from 2015 to now. A steeper line means faster urban expansion."
        )

    render_point_inspector("pt_exp", lu_se, CURRENT_YEAR - 1, "exp")

# 5. SIDE-BY-SIDE MAP
with t_sbs:
    st.markdown("### Side-by-Side Maps: Raw Satellite Image vs. Analyzed Map")
    s1, s2, s3 = st.columns([1.2, 1.3, 1])
    with s1:
        raw_sat = st.selectbox("Raw Satellite Source", ["Landsat", "Sentinel-2", "MODIS"], key="raw_sat_sel")
    with s2:
        res_map_type = st.selectbox(
            "Analyzed Result Map",
            ["Air Quality", "Land Use Land Cover", "Urban Heat Island", "Land Surface Temperature"],
            key="res_map_sel",
        )
    with s3:
        sbs_yr = st.slider("Year", 2018, 2025, year, key="sbs_yr_slider")

    sbs_m = fetch_year_metrics(GEE_PROJ, sbs_yr, season, AOI_GEOJSON_STR, AOI_BOUNDS_TUPLE)
    raw_url = fetch_raw_satellite_url(GEE_PROJ, sbs_yr, season, raw_sat, AOI_GEOJSON_STR, AOI_BOUNDS_TUPLE)

    if res_map_type == "Air Quality":
        res_url = sbs_m["aq_url"]
        res_legend = "aq"
        res_summary = f"Mean Tropospheric NO₂ ({sbs_yr}): **{fmt_v(sbs_m['mean_no2'], ' µmol/m²')}**"
    elif res_map_type == "Land Use Land Cover":
        res_url = sbs_m["lulc_url"]
        res_legend = "lulc"
        res_summary = f"Built-up Area ({sbs_yr}): **{fmt_v(sbs_m['built_km2'], ' km²')}** · Forest: **{fmt_v(sbs_m['forest_km2'], ' km²')}**"
    elif res_map_type == "Urban Heat Island":
        res_url = sbs_m["uhi_url"]
        res_legend = "uhi"
        res_summary = f"UHI Excess ({sbs_yr}): **{fmt_v(sbs_m['uhi_val'], ' °C')}**"
    else:
        res_url = sbs_m["lst_url"]
        res_legend = "lst"
        res_summary = f"Mean LST ({sbs_yr}): **{fmt_v(sbs_m['mean_lst'], ' °C')}**"

    left_m, right_m = st.columns(2)
    with left_m:
        st.markdown(f"**Raw {raw_sat} Satellite Image ({sbs_yr})**")
        show_map(
            make_folium_map(AOI_GEOJSON, AOI_BOUNDS, CENTROID, basemap, 1.0, raw_url, f"Raw {raw_sat}", show_aoi, legend_key="raw"),
            height=450,
            key=f"sbs_left_{raw_sat}_{sbs_yr}_{season}",
        )
    with right_m:
        st.markdown(f"**Analyzed {res_map_type} Map ({sbs_yr})**")
        sbs_map_state = show_map(
            make_folium_map(
                AOI_GEOJSON, AOI_BOUNDS, CENTROID, basemap, opacity, res_url, res_map_type, show_aoi,
                legend_key=res_legend,
                legend_items=aq_legend_items("NO₂") if res_legend == "aq" else None,
                legend_title="NO₂ (µmol/m²)" if res_legend == "aq" else None,
            ),
            height=450,
            key=f"sbs_right_{res_map_type}_{sbs_yr}_{season}",
            point_key="pt_sbs",
        )

    st.info(res_summary)

    render_point_inspector("pt_sbs", season, sbs_yr, "sbs")

    mo_col, yr_col = st.columns(2)
    with mo_col:
        mo_df = fetch_monthly_series(GEE_PROJ, sbs_yr, AOI_GEOJSON_STR, AOI_BOUNDS_TUPLE)
        st.plotly_chart(
            clean_chart(px.bar(mo_df, x="Month", y="NO₂ (µmol/m²)", color_discrete_sequence=["#16877F"]), f"Monthly NO₂ ({sbs_yr})", 280),
            use_container_width=True,
        )
        st.caption("Average tropospheric NO₂ for each month of the selected year over the whole city.")
    with yr_col:
        yr_series = fetch_yearly_series(GEE_PROJ, season, AOI_GEOJSON_STR, AOI_BOUNDS_TUPLE)
        st.plotly_chart(
            clean_chart(px.line(yr_series, x="Year", y="Land Surface Temp (°C)", markers=True, color_discrete_sequence=["#2878A5"]), "Yearly LST (2018–2025)", 280),
            use_container_width=True,
        )
        st.caption("Average land surface temperature (°C) for each year, 2018–2025.")

# 6. CORRELATION (ALL LAYERS TO EACH OTHER)
with t_corr:
    st.markdown("### Correlation Between All Layers (1-to-1 & Full Matrix)")
    c_yr, c_aq = st.columns([1.4, 1])
    with c_yr:
        yr_sel = st.slider("Select Years", 2018, 2025, (2018, 2025), key="corr_years")
    with c_aq:
        corr_aq_param = st.selectbox(
            "Air Quality Parameter",
            list(AQ_PARAMETERS.keys()),
            index=0,
            key="corr_aq_param",
        )

    corr_aq_unit = AQ_PARAMETERS[corr_aq_param]["unit"]
    aq_series_col = f"Air Quality / {corr_aq_param} ({corr_aq_unit})"

    all_layer_cols = [
        aq_series_col,
        "UHI Anomaly (°C)",
        "Land Surface Temp (°C)",
        "Urban Expansion (Built-up km²)",
        "Trees / Forest (km²)",
        "Crops (km²)",
        "Grass / Shrub (km²)",
        "Bare Ground (km²)",
    ]

    yearly_df = fetch_yearly_series(GEE_PROJ, season, AOI_GEOJSON_STR, AOI_BOUNDS_TUPLE, corr_aq_param)
    sub_yr = yearly_df[(yearly_df["Year"] >= yr_sel[0]) & (yearly_df["Year"] <= yr_sel[1])].copy()
    avail_cols = [c for c in all_layer_cols if c in sub_yr.columns]

    st.markdown("#### 1-to-1 Correlation (Any Two Layers)")
    c_a, c_b = st.columns(2)
    p_x = c_a.selectbox("Layer 1 (X)", avail_cols, index=0, key="corr_p1")
    p_y = c_b.selectbox("Layer 2 (Y)", avail_cols, index=min(1, len(avail_cols) - 1), key="corr_p2")

    st_1to1 = pairwise_stats(sub_yr[p_x], sub_yr[p_y])
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Pearson r", f"{st_1to1['r']:.3f}" if not np.isnan(st_1to1["r"]) else "N/A", corr_strength(st_1to1["r"]))
    m2.metric("R²", f"{st_1to1['r2']:.3f}" if not np.isnan(st_1to1["r2"]) else "N/A")
    m3.metric("Spearman ρ", f"{st_1to1['rho']:.3f}" if not np.isnan(st_1to1["rho"]) else "N/A")
    m4.metric("p-value", f"{st_1to1['p']:.4f}" if not np.isnan(st_1to1["p"]) else "N/A", f"{yr_sel[0]}–{yr_sel[1]}")

    cols_1to1 = list(dict.fromkeys(["Year", p_x, p_y]))
    xy_pts = sub_yr[cols_1to1].dropna().copy()
    if p_x == p_y and p_x in xy_pts.columns:
        xy_pts["_y_val"] = xy_pts[p_x]
        y_plot_col = "_y_val"
    else:
        y_plot_col = p_y

    fig_1to1 = px.scatter(xy_pts, x=p_x, y=y_plot_col, text="Year", color_discrete_sequence=["#16877F"])
    fig_1to1.update_traces(marker=dict(size=10), textposition="top center")
    fig_1to1.update_yaxes(title_text=p_y)
    if len(xy_pts) >= 2 and not np.isnan(st_1to1["slope"]):
        xl = np.linspace(xy_pts[p_x].min(), xy_pts[p_x].max(), 40)
        fig_1to1.add_trace(
            go.Scatter(
                x=xl,
                y=st_1to1["intercept"] + st_1to1["slope"] * xl,
                mode="lines",
                name="Fit",
                line=dict(color="#263F4D", width=2.5, dash="dash"),
            )
        )
    st.plotly_chart(clean_chart(fig_1to1, f"1-to-1 Correlation: {p_x} vs {p_y} ({yr_sel[0]}–{yr_sel[1]})", 340), use_container_width=True)
    st.caption("Each dot is one year. The dashed line is the best-fit trend; the closer the dots sit to it, the stronger the relationship between the two layers.")

    st.divider()
    st.markdown(f"#### All-Layers Correlation Matrix & Co-Trends ({yr_sel[0]}–{yr_sel[1]})")
    selected_matrix_cols = st.multiselect(
        "Layers Included in Multi-Layer Comparison",
        avail_cols,
        default=avail_cols[:4],
        key="corr_multi_layers",
    )

    if len(selected_matrix_cols) >= 2:
        cols_m = list(dict.fromkeys(["Year"] + selected_matrix_cols))
        sub_m = sub_yr[cols_m].dropna()
        left_c, right_c = st.columns([1.15, 1.25])
        with left_c:
            if len(sub_m) >= 2:
                fig_hm = px.imshow(
                    sub_m[selected_matrix_cols].corr(),
                    text_auto=".2f",
                    zmin=-1,
                    zmax=1,
                    color_continuous_scale="RdBu_r",
                )
                st.plotly_chart(clean_chart(fig_hm, "All-Layers Correlation Matrix (r)", 380), use_container_width=True)
                st.caption("Pearson r between every pair of layers: +1 = rise together, −1 = move in opposite directions, 0 = no linear link.")
        with right_c:
            if len(sub_m) >= 2:
                norm = pd.DataFrame({"Year": sub_m["Year"]})
                for col_n in selected_matrix_cols:
                    s = sub_m[col_n].astype(float)
                    span = s.max() - s.min()
                    norm[col_n] = ((s - s.min()) / span * 100.0) if span > 1e-9 else 50.0
                fig_multi = px.line(
                    norm.melt(id_vars="Year", var_name="Layer", value_name="Normalized (0–100)"),
                    x="Year",
                    y="Normalized (0–100)",
                    color="Layer",
                    markers=True,
                    color_discrete_sequence=PALETTE + ["#0284C7", "#DC2626", "#647786"],
                )
                st.plotly_chart(clean_chart(fig_multi, "Normalized Multi-Layer Co-Trend (0–100)", 380), use_container_width=True)
                st.caption("Every layer rescaled to 0–100 so their trends can be compared on one axis despite different units.")
    else:
        st.info("Select at least two layers above to compute the cross-layer correlation matrix.")

    # ----------------------------------------------------------------------- #
    # NEW: Real-Data Correlation by Year (from actual produced yearly series)
    # ----------------------------------------------------------------------- #
    st.divider()
    st.markdown("### Real-Data Correlation by Year (Computed from Produced Data)")
    st.caption(
        "This section computes correlations directly from the actual yearly data "
        "generated by the dashboard (2018–2025). Use the filter to pick any single year "
        "or a range of years."
    )

    rcol1, rcol2 = st.columns([1.6, 1])
    with rcol1:
        corr_real_years = st.slider(
            "Filter by Year (start, end)",
            2018,
            2025,
            (2018, 2025),
            key="corr_real_years",
        )
    with rcol2:
        corr_real_param = st.selectbox(
            "Air Quality Parameter for Real Correlation",
            list(AQ_PARAMETERS.keys()),
            index=0,
            key="corr_real_aq_param",
        )

    real_unit = AQ_PARAMETERS[corr_real_param]["unit"]
    real_aq_col = f"Air Quality / {corr_real_param} ({real_unit})"

    real_yearly_df = fetch_yearly_series(
        GEE_PROJ,
        season,
        AOI_GEOJSON_STR,
        AOI_BOUNDS_TUPLE,
        corr_real_param,
    )

    real_all_cols = [
        real_aq_col,
        "UHI Anomaly (°C)",
        "Land Surface Temp (°C)",
        "Urban Expansion (Built-up km²)",
        "Trees / Forest (km²)",
        "Crops (km²)",
        "Grass / Shrub (km²)",
        "Bare Ground (km²)",
    ]
    real_avail_cols = [c for c in real_all_cols if c in real_yearly_df.columns]

    real_sub = real_yearly_df[
        (real_yearly_df["Year"] >= corr_real_years[0])
        & (real_yearly_df["Year"] <= corr_real_years[1])
    ].copy()

    st.markdown(
        f"**Real yearly data used:** {len(real_sub)} years "
        f"({corr_real_years[0]}–{corr_real_years[1]})"
    )

    if len(real_sub) >= 3:
        real_x = st.selectbox(
            "Real Data Layer 1 (X)",
            real_avail_cols,
            index=0,
            key="real_corr_x",
        )
        real_y = st.selectbox(
            "Real Data Layer 2 (Y)",
            real_avail_cols,
            index=min(1, len(real_avail_cols) - 1),
            key="real_corr_y",
        )

        real_stats = pairwise_stats(real_sub[real_x], real_sub[real_y])
        rm1, rm2, rm3, rm4 = st.columns(4)
        rm1.metric(
            "Pearson r",
            f"{real_stats['r']:.3f}" if not np.isnan(real_stats["r"]) else "N/A",
            corr_strength(real_stats["r"]),
        )
        rm2.metric(
            "R²",
            f"{real_stats['r2']:.3f}" if not np.isnan(real_stats["r2"]) else "N/A",
        )
        rm3.metric(
            "Spearman ρ",
            f"{real_stats['rho']:.3f}" if not np.isnan(real_stats["rho"]) else "N/A",
        )
        rm4.metric(
            "p-value",
            f"{real_stats['p']:.4f}" if not np.isnan(real_stats["p"]) else "N/A",
            f"n={real_stats['n']}",
        )

        real_pts = real_sub[list(dict.fromkeys(["Year", real_x, real_y]))].dropna().copy()
        if real_x == real_y and real_x in real_pts.columns:
            real_pts["_y_val"] = real_pts[real_x]
            real_y_plot = "_y_val"
        else:
            real_y_plot = real_y

        fig_real = px.scatter(
            real_pts,
            x=real_x,
            y=real_y_plot,
            text="Year",
            color_discrete_sequence=["#16877F"],
        )
        fig_real.update_traces(marker=dict(size=11), textposition="top center")
        fig_real.update_yaxes(title_text=real_y)
        if len(real_pts) >= 2 and not np.isnan(real_stats["slope"]):
            xl = np.linspace(real_pts[real_x].min(), real_pts[real_x].max(), 40)
            fig_real.add_trace(
                go.Scatter(
                    x=xl,
                    y=real_stats["intercept"] + real_stats["slope"] * xl,
                    mode="lines",
                    name="Fit",
                    line=dict(color="#263F4D", width=2.5, dash="dash"),
                )
            )
        st.plotly_chart(
            clean_chart(
                fig_real,
                f"Real-Data Correlation: {real_x} vs {real_y} "
                f"({corr_real_years[0]}–{corr_real_years[1]})",
                360,
            ),
            use_container_width=True,
        )
        st.caption("Correlation of the two chosen layers from the real yearly data; each dot is a year and the dashed line is the fitted trend.")

        # Per-year correlation plots for each selected year
        st.markdown("#### Correlation Plotted Per Year (From Real Data)")
        year_options = sorted(real_sub["Year"].unique().tolist())
        chosen_year = st.selectbox(
            "Select a single year to inspect its real-data scatter",
            year_options,
            index=len(year_options) - 1,
            key="real_corr_single_year",
        )
        year_df = real_sub[real_sub["Year"] == chosen_year]
        if len(year_df) >= 2:
            year_stats = pairwise_stats(year_df[real_x], year_df[real_y])
            ycols = st.columns(3)
            ycols[0].metric("Year", str(chosen_year))
            ycols[1].metric(
                "Pearson r (year)",
                f"{year_stats['r']:.3f}" if not np.isnan(year_stats["r"]) else "N/A",
            )
            ycols[2].metric(
                "Spearman ρ (year)",
                f"{year_stats['rho']:.3f}" if not np.isnan(year_stats["rho"]) else "N/A",
            )
            ypts = year_df[list(dict.fromkeys(["Year", real_x, real_y]))].dropna().copy()
            if real_x == real_y and real_x in ypts.columns:
                ypts["_y_val"] = ypts[real_x]
                yplot = "_y_val"
            else:
                yplot = real_y
            fig_year = px.scatter(
                ypts,
                x=real_x,
                y=yplot,
                text="Year",
                color_discrete_sequence=["#2878A5"],
            )
            fig_year.update_traces(marker=dict(size=11), textposition="top center")
            fig_year.update_yaxes(title_text=real_y)
            st.plotly_chart(
                clean_chart(
                    fig_year,
                    f"Real Data for {chosen_year}: {real_x} vs {real_y}",
                    320,
                ),
                use_container_width=True,
            )
            st.caption("Values of the two chosen layers for the single selected year.")
        else:
            st.info("Not enough data points for a single-year scatter plot.")

        # Full real-data correlation matrix for the selected year range
        st.markdown("#### Real-Data Correlation Matrix (Selected Years)")
        if len(real_sub) >= 2:
            real_matrix = real_sub[real_avail_cols].corr()
            fig_real_hm = px.imshow(
                real_matrix,
                text_auto=".2f",
                zmin=-1,
                zmax=1,
                color_continuous_scale="RdBu_r",
            )
            st.plotly_chart(
                clean_chart(
                    fig_real_hm,
                    f"Real-Data Correlation Matrix ({corr_real_years[0]}–{corr_real_years[1]})",
                    420,
                ),
                use_container_width=True,
            )
            st.caption("Pearson correlation between every pair of real yearly layers over the selected year range.")
    else:
        st.info("Select a year range with at least 3 years to compute real-data correlations.")