"""Sensor registry: collections, band names, scale factors, QA masks.

Fixes & Modifications
---------------------
* **Full Landsat archive support**: L5 (1984–2012), L7 (1999–2022),
  L8 (2013–present), L9 (2021–present).
* **Landsat 7 SLC-off**: Retained. Scan-line gaps are automatically
  filled by median compositing across overlapping paths.
* **Sentinel-2 & Sentinel-5P**: Active & ongoing.
* Real-time resolution ensures queries extend to the current date.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# QA masks (Landsat Collection 2 QA_PIXEL bits)
# ---------------------------------------------------------------------------
QA_FILL = 1 << 0
QA_DILATED_CLOUD = 1 << 1
QA_CLOUD = 1 << 3
QA_CLOUD_SHADOW = 1 << 4
QA_SNOW = 1 << 5
QA_CIRRUS = 1 << 14

DEFAULT_QA_REJECT = (
    QA_FILL
    | QA_DILATED_CLOUD
    | QA_CLOUD
    | QA_CLOUD_SHADOW
    | QA_SNOW
    | QA_CIRRUS
)

# ---------------------------------------------------------------------------
# Sentinel-2 scaling & QA
# ---------------------------------------------------------------------------
S2_SCALE = 0.0001
S2_REFLECTANCE_BANDS = (
    "B1", "B2", "B3", "B4", "B5", "B6", "B7",
    "B8", "B8A", "B9", "B11", "B12",
)

S2_QA60_OPAQUE = 1 << 10
S2_QA60_CIRRUS = 1 << 11
S2_CLD_PRB_HIGH = 60


def today_iso() -> str:
    """Return the current UTC date as an ISO string YYYY-MM-DD."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def resolve_end_date(end: Optional[str]) -> str:
    """Normalise an end-date argument for Earth Engine."""
    if end is None or (isinstance(end, str) and end.lower() in ("today", "now")):
        return today_iso()
    if (
        isinstance(end, str)
        and len(end) == 10
        and end[4] == "-"
        and end[7] == "-"
    ):
        return end
    raise ValueError(
        f"invalid end date: {end!r}; use 'YYYY-MM-DD', 'today', or None"
    )


# ---------------------------------------------------------------------------
# Mission definition
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Mission:
    """One satellite mission with its real availability window."""

    key: str
    label: str
    collection: str
    start: str
    end: Optional[str]
    optical: Tuple[str, ...]
    common: Tuple[str, ...]
    thermal: Optional[str]
    optical_scale: Tuple[float, float] = (0.0000275, -0.2)
    thermal_scale: Tuple[float, float] = (0.00341802, 149.0)
    cloud_property: str = "CLOUD_COVER"
    qa_reject: int = DEFAULT_QA_REJECT
    notes: str = ""

    @property
    def is_landsat(self) -> bool:
        return self.collection.startswith("LANDSAT/")

    @property
    def is_ongoing(self) -> bool:
        return self.end is None

    @property
    def all_source_bands(self) -> Tuple[str, ...]:
        bands = list(self.optical)
        if self.thermal:
            bands.append(self.thermal)
        return tuple(bands)

    @property
    def all_common_bands(self) -> Tuple[str, ...]:
        bands = list(self.common)
        if self.thermal:
            bands.append("thermal")
        return tuple(bands)


# ---------------------------------------------------------------------------
# Landsat 5 / 7 band ordering (TM / ETM+): same visible+SWIR band layout
# ---------------------------------------------------------------------------
_LTM_OPTICAL = ("SR_B1", "SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B7")
_LTM_COMMON = ("blue", "green", "red", "nir", "swir1", "swir2")

# Landsat 8 / 9 band ordering (OLI / OLI-2)
_L8_OPTICAL = ("SR_B2", "SR_B3", "SR_B4", "SR_B5", "SR_B6", "SR_B7")
_L8_COMMON = ("blue", "green", "red", "nir", "swir1", "swir2")

# ---------------------------------------------------------------------------
# Landsat 5 + 7 + 8 + 9 active missions
# ---------------------------------------------------------------------------
LANDSAT_MISSIONS: Tuple[Mission, ...] = (
    Mission(
        key="L5",
        label="Landsat 5 TM",
        collection="LANDSAT/LT05/C02/T1_L2",
        start="1984-03-01",
        end="2012-05-06",
        optical=_LTM_OPTICAL,
        common=_LTM_COMMON,
        thermal="ST_B6",
        notes="Legacy TM sensor; used pre-2013.",
    ),
    Mission(
        key="L7",
        label="Landsat 7 ETM+",
        collection="LANDSAT/LE07/C02/T1_L2",
        start="1999-05-28",
        end="2022-04-06",
        optical=_LTM_OPTICAL,
        common=_LTM_COMMON,
        thermal="ST_B6",
        notes=(
            "SLC failed 2003-05-31 causing scan-line gaps; median compositing "
            "and time-series merging fill these gaps."
        ),
    ),
    Mission(
        key="L8",
        label="Landsat 8 OLI/TIRS",
        collection="LANDSAT/LC08/C02/T1_L2",
        start="2013-03-18",
        end=None,
        optical=_L8_OPTICAL,
        common=_L8_COMMON,
        thermal="ST_B10",
    ),
    Mission(
        key="L9",
        label="Landsat 9 OLI-2/TIRS-2",
        collection="LANDSAT/LC09/C02/T1_L2",
        start="2021-10-31",
        end=None,
        optical=_L8_OPTICAL,
        common=_L8_COMMON,
        thermal="ST_B10",
    ),
)

# ---------------------------------------------------------------------------
# Sentinel-2 configuration
# ---------------------------------------------------------------------------
SENTINEL2 = Mission(
    key="S2",
    label="Sentinel-2 MSI",
    collection="COPERNICUS/S2_SR_HARMONIZED",
    start="2015-06-23",
    end=None,
    optical=("B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B11", "B12"),
    common=(
        "blue", "green", "red",
        "rededge1", "rededge2", "rededge3",
        "nir", "rededge4",
        "swir1", "swir2",
    ),
    thermal=None,
    optical_scale=(S2_SCALE, 0.0),
    cloud_property="CLOUDY_PIXEL_PERCENTAGE",
)

# ---------------------------------------------------------------------------
# Sentinel-5P air quality products
# ---------------------------------------------------------------------------
AIR_QUALITY: Dict[str, Dict[str, object]] = {
    "NO2": {
        "collection": "COPERNICUS/S5P/NRTI/L3_NO2",
        "band": "NO2_column_number_density",
        "qa_band": "qa_value",
        "units": "mol/m^2",
        "start": "2018-07-10",
        "scale": 1000,
        "description": "Tropospheric NO2 column density",
    },
    "CO": {
        "collection": "COPERNICUS/S5P/NRTI/L3_CO",
        "band": "CO_column_number_density",
        "qa_band": "qa_value",
        "units": "mol/m^2",
        "start": "2018-07-10",
        "scale": 7000,
        "description": "Carbon monoxide total column",
    },
    "AER_AI": {
        "collection": "COPERNICUS/S5P/NRTI/L3_AER_AI",
        "band": "absorbing_aerosol_index",
        "qa_band": "qa_value",
        "units": "index",
        "start": "2018-07-10",
        "scale": 7000,
        "description": "Absorbing aerosol index (UV)",
    },
}

DEM_COLLECTION = "USGS/SRTMGL1_003"
WORLDCOVER_COLLECTION = "ESA/WorldCover/v200"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def select_landsat_missions(
    start: str, end: Optional[str] = None
) -> List[Tuple[Mission, str, str]]:
    """Return all Landsat missions with data in [start, end] plus their
    effective bounds."""
    end_iso = resolve_end_date(end)
    selected: List[Tuple[Mission, str, str]] = []
    for mission in LANDSAT_MISSIONS:
        lo = max(start, mission.start)
        hi = end_iso if mission.end is None else min(end_iso, mission.end)
        if lo < hi:
            selected.append((mission, lo, hi))
    return selected


def sentinel2_window(
    start: str, end: Optional[str] = None
) -> Optional[Tuple[str, str]]:
    end_iso = resolve_end_date(end)
    lo = max(start, SENTINEL2.start)
    hi = end_iso if SENTINEL2.end is None else min(end_iso, SENTINEL2.end)
    if lo < hi:
        return (lo, hi)
    return None


def air_quality_window(
    start: str, end: Optional[str] = None, product: str = "NO2"
) -> Optional[Tuple[str, str]]:
    end_iso = resolve_end_date(end)
    spec = AIR_QUALITY[product]
    lo = max(start, str(spec["start"]))
    if lo < end_iso:
        return (lo, end_iso)
    return None


def mission_for_key(key: str) -> Mission:
    for mission in LANDSAT_MISSIONS:
        if mission.key == key:
            return mission
    if key == SENTINEL2.key:
        return SENTINEL2
    raise KeyError(f"unknown mission key: {key}")


def availability_summary(
    start: str, end: Optional[str] = None
) -> List[Dict[str, str]]:
    end_iso = resolve_end_date(end)
    rows = []

    for mission, lo, hi in select_landsat_missions(start, end_iso):
        rows.append(
            {
                "sensor": "landsat",
                "mission": mission.key,
                "label": mission.label,
                "collection": mission.collection,
                "start": lo,
                "end": hi,
                "ongoing": "yes" if mission.is_ongoing else "no",
            }
        )

    s2 = sentinel2_window(start, end_iso)
    if s2:
        rows.append(
            {
                "sensor": "sentinel2",
                "mission": "S2",
                "label": SENTINEL2.label,
                "collection": SENTINEL2.collection,
                "start": s2[0],
                "end": s2[1],
                "ongoing": "yes",
            }
        )

    for product in AIR_QUALITY:
        aq = air_quality_window(start, end_iso, product)
        if aq:
            rows.append(
                {
                    "sensor": "sentinel5p",
                    "mission": product,
                    "label": AIR_QUALITY[product].get("description", product),
                    "collection": AIR_QUALITY[product]["collection"],
                    "start": aq[0],
                    "end": aq[1],
                    "ongoing": "yes",
                }
            )

    return rows