"""
urban_monitoring.realtime
==========================

Real-time satellite data monitoring and incremental update engine.

Monitors Earth Engine collections for newly ingested scenes and
triggers processing when new data becomes available.

Supports:
- Landsat 8/9 Collection 2 (16-day revisit)
- Sentinel-2 Level-2A (5-day revisit)
- Sentinel-5P TROPOMI (daily)
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import ee

LOG = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Collection metadata
# ---------------------------------------------------------------------------

COLLECTION_INFO = {
    "landsat8": {
        "collection_id": "LANDSAT/LC08/C02/T1_L2",
        "revisit_days": 16,
        "start_date": "2013-03-18",
        "bands_check": "SR_B4",
        "sensor_label": "Landsat 8 OLI",
    },
    "landsat9": {
        "collection_id": "LANDSAT/LC09/C02/T1_L2",
        "revisit_days": 16,
        "start_date": "2021-10-31",
        "bands_check": "SR_B4",
        "sensor_label": "Landsat 9 OLI-2",
    },
    "sentinel2": {
        "collection_id": "COPERNICUS/S2_SR_HARMONIZED",
        "revisit_days": 5,
        "start_date": "2015-06-23",
        "bands_check": "B4",
        "sensor_label": "Sentinel-2 MSI",
    },
    "sentinel5p_no2": {
        "collection_id": "COPERNICUS/S5P/OFFL/L3_NO2",
        "revisit_days": 1,
        "start_date": "2018-07-10",
        "bands_check": "tropospheric_NO2_column_number_density",
        "sensor_label": "Sentinel-5P NO2",
    },
    "sentinel5p_co": {
        "collection_id": "COPERNICUS/S5P/OFFL/L3_CO",
        "revisit_days": 1,
        "start_date": "2018-11-22",
        "bands_check": "CO_column_number_density",
        "sensor_label": "Sentinel-5P CO",
    },
    "sentinel5p_aerosol": {
        "collection_id": "COPERNICUS/S5P/OFFL/L3_AER_AI",
        "revisit_days": 1,
        "start_date": "2018-07-10",
        "bands_check": "absorbing_aerosol_index",
        "sensor_label": "Sentinel-5P Aerosol",
    },
}


class RealtimeMonitor:
    """
    Monitor satellite data availability and trigger updates.

    Parameters
    ----------
    aoi : ee.Geometry or ee.FeatureCollection
    config : Configuration
    project_root : Path
    """

    def __init__(self, aoi: Any, config: Any,
                 project_root: Optional[Path] = None) -> None:
        self.aoi = aoi
        self.config = config
        self.root = Path(project_root) if project_root else Path.cwd()
        self._state_file = self.root / "outputs" / "data" / "realtime_state.json"

    def _load_state(self) -> Dict[str, str]:
        """Load last-checked dates from state file."""
        if self._state_file.exists():
            return json.loads(self._state_file.read_text())
        return {}

    def _save_state(self, state: Dict[str, str]) -> None:
        """Save state to file."""
        self._state_file.parent.mkdir(parents=True, exist_ok=True)
        self._state_file.write_text(json.dumps(state, indent=2))

    def check_new_data(
        self,
        collections: Optional[List[str]] = None,
        lookback_days: int = 30,
        cloud_threshold: float = 40,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Check for newly available scenes since last check.

        Parameters
        ----------
        collections : list of str, optional
            Collection keys from COLLECTION_INFO. Default: all.
        lookback_days : int
            How far back to look for new scenes.
        cloud_threshold : float
            Maximum cloud cover percentage.

        Returns
        -------
        dict : {collection_key: {new_scenes, latest_date, total_in_window, ...}}
        """
        if collections is None:
            collections = list(COLLECTION_INFO.keys())

        state = self._load_state()
        results = {}
        now = datetime.now()
        window_start = now - timedelta(days=lookback_days)

        for key in collections:
            info = COLLECTION_INFO.get(key)
            if info is None:
                LOG.warning("Unknown collection: %s", key)
                continue

            last_checked = state.get(key)
            if last_checked:
                check_from = max(
                    datetime.fromisoformat(last_checked),
                    window_start
                )
            else:
                check_from = window_start

            try:
                col = (
                    ee.ImageCollection(info["collection_id"])
                    .filterBounds(self.aoi)
                    .filterDate(
                        check_from.strftime("%Y-%m-%d"),
                        now.strftime("%Y-%m-%d"),
                    )
                )

                # Apply cloud filter for optical sensors
                if "landsat" in key:
                    col = col.filter(ee.Filter.lt("CLOUD_COVER", cloud_threshold))
                elif "sentinel2" in key:
                    col = col.filter(
                        ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", cloud_threshold)
                    )

                n_scenes = col.size().getInfo()

                # Get latest scene date
                latest_date = None
                if n_scenes > 0:
                    latest = col.sort("system:time_start", False).first()
                    ts = latest.get("system:time_start").getInfo()
                    if ts:
                        latest_date = datetime.fromtimestamp(ts / 1000).strftime("%Y-%m-%d")

                results[key] = {
                    "sensor": info["sensor_label"],
                    "collection_id": info["collection_id"],
                    "new_scenes": n_scenes,
                    "latest_date": latest_date,
                    "checked_from": check_from.strftime("%Y-%m-%d"),
                    "checked_to": now.strftime("%Y-%m-%d"),
                    "has_new_data": n_scenes > 0,
                    "revisit_days": info["revisit_days"],
                }

                # Update state
                state[key] = now.isoformat()

            except Exception as exc:
                LOG.error("Error checking %s: %s", key, exc)
                results[key] = {
                    "sensor": info["sensor_label"],
                    "error": str(exc),
                    "has_new_data": False,
                }

        self._save_state(state)
        return results

    def get_latest_scenes(
        self,
        collection_key: str,
        n_scenes: int = 5,
        cloud_threshold: float = 30,
    ) -> List[Dict[str, Any]]:
        """
        Get metadata for the N most recent scenes.

        Returns list of dicts with scene metadata.
        """
        info = COLLECTION_INFO.get(collection_key)
        if info is None:
            return []

        col = (
            ee.ImageCollection(info["collection_id"])
            .filterBounds(self.aoi)
            .sort("system:time_start", False)
            .limit(n_scenes * 3)  # over-fetch to allow for cloud filtering
        )

        if "landsat" in collection_key:
            col = col.filter(ee.Filter.lt("CLOUD_COVER", cloud_threshold))
        elif "sentinel2" in collection_key:
            col = col.filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", cloud_threshold))

        col = col.limit(n_scenes)
        scene_list = col.toList(n_scenes)

        scenes = []
        for i in range(min(n_scenes, col.size().getInfo())):
            img = ee.Image(scene_list.get(i))
            props = img.toDictionary().getInfo()
            ts = props.get("system:time_start")
            scenes.append({
                "scene_id": props.get("system:index", f"scene_{i}"),
                "date": datetime.fromtimestamp(ts / 1000).strftime("%Y-%m-%d") if ts else None,
                "cloud_cover": props.get("CLOUD_COVER") or props.get("CLOUDY_PIXEL_PERCENTAGE"),
                "sensor": info["sensor_label"],
            })

        return scenes

    def next_expected_acquisition(self, collection_key: str) -> Optional[str]:
        """Estimate when the next scene will be available for the AOI."""
        scenes = self.get_latest_scenes(collection_key, n_scenes=1,
                                         cloud_threshold=100)
        if not scenes or not scenes[0].get("date"):
            return None

        info = COLLECTION_INFO[collection_key]
        last = datetime.strptime(scenes[0]["date"], "%Y-%m-%d")
        # GEE ingestion lag is typically 1-3 days for Landsat, hours for S5P
        ingestion_lag = 3 if "landsat" in collection_key else 1
        expected = last + timedelta(days=info["revisit_days"] + ingestion_lag)
        return expected.strftime("%Y-%m-%d")

    def format_status(self, results: Dict[str, Dict[str, Any]]) -> str:
        """Format check results as text."""
        lines = ["Real-time Data Availability", "=" * 50]
        for key, r in results.items():
            if "error" in r:
                lines.append(f"  ✗ {r['sensor']}: {r['error']}")
            elif r["has_new_data"]:
                lines.append(
                    f"  ✓ {r['sensor']}: {r['new_scenes']} new scenes "
                    f"(latest: {r['latest_date']})"
                )
            else:
                lines.append(f"  — {r['sensor']}: no new data since {r['checked_from']}")
        return "\n".join(lines)