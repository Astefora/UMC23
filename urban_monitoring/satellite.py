"""Satellite image processing: harmonisation, masking, composites.

Everything in this module builds Earth Engine computation graphs without
hitting the server until .getInfo() or extraction runs.

Fixed Bugs
----------
1. `annual_composites()` used `calendarRange(year, year, "year")` which is
   invalid -- Earth Engine's `calendarRange` filter only accepts `"month"`,
   `"day_of_month"`, `"day_of_year"`, `"day_of_week"`, `"hour"`, or
   `"minute"`. Replaced with `filterDate()`.
2. `monthly_composites()` had the same bug -- fixed with `filterDate()`.
3. `harmonize_sentinel2()` referenced band `CLD_PRB` which does not exist in
   `COPERNICUS/S2_SR_HARMONIZED`. Replaced with `MSK_CLDPRB` (with graceful
   fallback if the band is unavailable).
4. `sentinel2_collection()` called `.distinct()`, which converted the
   `ImageCollection` into a `FeatureCollection`. Fixed by wrapping the result
   in `ee.ImageCollection()`.
5. `landsat_collection()` now supports full L5/L7/L8/L9 archive with an
   optional `exclude_l7_slc_off` flag to drop post-2003 Landsat 7 scenes.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional, Sequence, Tuple

from .sensors import (
    AIR_QUALITY,
    DEM_COLLECTION,
    DEFAULT_QA_REJECT,
    Mission,
    S2_CLD_PRB_HIGH,
    S2_QA60_CIRRUS,
    S2_QA60_OPAQUE,
    S2_REFLECTANCE_BANDS,
    SENTINEL2,
    air_quality_window,
    resolve_end_date,
    select_landsat_missions,
    sentinel2_window,
    today_iso,
)

logger = logging.getLogger(__name__)

REDUCERS = ("median", "mean", "min", "max", "mode")
CORE_BANDS = ("blue", "green", "red", "nir", "swir1", "swir2")

# Landsat 7 Scan-Line Corrector failure date
L7_SLC_OFF_DATE = "2003-05-31"


def _ee():
    try:
        import ee
    except ImportError as exc:
        raise RuntimeError(
            "earthengine-api is not installed. Run: pip install earthengine-api"
        ) from exc
    return ee


class SpectralIndices:
    """Spectral indices, each added as a new band with a canonical name."""

    @staticmethod
    def add_ndvi(image, nir: str = "nir", red: str = "red"):
        return image.addBands(
            image.normalizedDifference([nir, red]).rename("NDVI")
        )

    @staticmethod
    def add_evi(image, nir: str = "nir", red: str = "red", blue: str = "blue"):
        return image.addBands(
            image.expression(
                "2.5 * ((NIR - RED) / (NIR + 6 * RED - 7.5 * BLUE + 1))",
                {
                    "NIR": image.select(nir),
                    "RED": image.select(red),
                    "BLUE": image.select(blue),
                },
            ).rename("EVI")
        )

    @staticmethod
    def add_savi(image, nir: str = "nir", red: str = "red", l_factor: float = 0.5):
        return image.addBands(
            image.expression(
                "((NIR - RED) / (NIR + RED + L)) * (1 + L)",
                {
                    "NIR": image.select(nir),
                    "RED": image.select(red),
                    "L": l_factor,
                },
            ).rename("SAVI")
        )

    @staticmethod
    def add_ndwi(image, green: str = "green", nir: str = "nir"):
        return image.addBands(
            image.normalizedDifference([green, nir]).rename("NDWI")
        )

    @staticmethod
    def add_mndwi(image, green: str = "green", swir1: str = "swir1"):
        return image.addBands(
            image.normalizedDifference([green, swir1]).rename("MNDWI")
        )

    @staticmethod
    def add_ndbi(image, swir1: str = "swir1", nir: str = "nir"):
        return image.addBands(
            image.normalizedDifference([swir1, nir]).rename("NDBI")
        )

    @staticmethod
    def add_ndmi(image, nir: str = "nir", swir1: str = "swir1"):
        return image.addBands(
            image.normalizedDifference([nir, swir1]).rename("NDMI")
        )

    @staticmethod
    def add_bsi(
        image,
        blue: str = "blue",
        red: str = "red",
        nir: str = "nir",
        swir1: str = "swir1",
    ):
        return image.addBands(
            image.expression(
                "((SWIR + RED) - (NIR + BLUE)) / ((SWIR + RED) + (NIR + BLUE))",
                {
                    "SWIR": image.select(swir1),
                    "RED": image.select(red),
                    "NIR": image.select(nir),
                    "BLUE": image.select(blue),
                },
            ).rename("BSI")
        )

    REQUIREMENTS = {
        "NDVI": ("nir", "red"),
        "EVI": ("nir", "red", "blue"),
        "SAVI": ("nir", "red"),
        "NDWI": ("green", "nir"),
        "MNDWI": ("green", "swir1"),
        "NDBI": ("swir1", "nir"),
        "NDMI": ("nir", "swir1"),
        "BSI": ("blue", "red", "nir", "swir1"),
    }

    @classmethod
    def validate_available(
        cls, available: Sequence[str]
    ) -> Tuple[List[str], List[str]]:
        available = set(available)
        ok = [
            name
            for name, req in cls.REQUIREMENTS.items()
            if all(b in available for b in req)
        ]
        missing = [name for name in cls.REQUIREMENTS if name not in ok]
        return ok, missing

    @classmethod
    def add_all(cls, image):
        available = image.bandNames().getInfo()
        ok, missing = cls.validate_available(available)
        if missing:
            logger.warning(
                "indices skipped, inputs unavailable: %s", ", ".join(missing)
            )
        for name in ok:
            image = getattr(cls, f"add_{name.lower()}")(image)
        return image


class SatelliteProcessor:
    """Harmonise, mask and composite optical imagery over an AOI."""

    def __init__(self, aoi, config):
        self.aoi = aoi
        self.config = config
        self.indices = SpectralIndices()

    # ---------------------------------------------------------------- Landsat
    def harmonize_landsat_mission(
        self, mission: Mission, qa_reject: int = DEFAULT_QA_REJECT
    ):
        _ee()
        optical = list(mission.optical)
        common = list(mission.common) + (["thermal"] if mission.thermal else [])
        scale, offset = mission.optical_scale
        t_scale, t_offset = mission.thermal_scale

        def harmonize(image):
            scaled = image.select(optical).multiply(scale).add(offset)
            if mission.thermal:
                scaled = scaled.addBands(
                    image.select([mission.thermal])
                    .multiply(t_scale)
                    .add(t_offset)
                )
            qa = image.select("QA_PIXEL")
            mask = qa.bitwiseAnd(qa_reject).eq(0)
            return (
                scaled.updateMask(mask)
                .rename(common)
                .copyProperties(
                    image,
                    [
                        "system:time_start",
                        "system:time_end",
                        "CLOUD_COVER",
                    ],
                )
                .set(
                    "mission",
                    mission.key,
                    "collection",
                    mission.collection,
                    "sensor",
                    "landsat",
                )
            )

        return harmonize

    def landsat_collection(
        self,
        start: str,
        end: Optional[str] = None,
        cloud_threshold: Optional[float] = None,
        qa_reject: int = DEFAULT_QA_REJECT,
        exclude_l7_slc_off: bool = False,
        include_l7: bool = True,
    ):
        """Build a merged Landsat 5/7/8/9 collection over the AOI.

        Parameters
        ----------
        exclude_l7_slc_off : bool
            If True, drop Landsat 7 scenes acquired after the 2003-05-31 SLC
            failure. Kept by default because median compositing across paths
            fills the gaps cleanly.
        include_l7 : bool
            If False, exclude Landsat 7 entirely (not recommended for
            historical Ethiopian coverage).
        """
        ee = _ee()
        end_iso = resolve_end_date(end)
        threshold = (
            self.config.get("processing.cloud_threshold", 20)
            if cloud_threshold is None
            else cloud_threshold
        )

        collections = []
        plan = select_landsat_missions(start, end_iso)

        for mission, lo, hi in plan:
            # Skip Landsat 7 entirely if disabled
            if mission.key == "L7" and not include_l7:
                logger.info("skipping Landsat 7 (include_l7=False)")
                continue

            # Optionally cap Landsat 7 at the SLC-off date
            if mission.key == "L7" and exclude_l7_slc_off:
                new_hi = min(hi, L7_SLC_OFF_DATE)
                if lo >= new_hi:
                    logger.info(
                        "skipping Landsat 7: SLC-off filter leaves no window"
                    )
                    continue
                hi = new_hi

            collection = (
                ee.ImageCollection(mission.collection)
                .filterBounds(self.aoi)
                .filterDate(lo, hi)
                .filter(ee.Filter.lt(mission.cloud_property, threshold))
                .map(self.harmonize_landsat_mission(mission, qa_reject))
            )
            collections.append(collection)
            logger.info(
                "%s: %s .. %s (cloud < %s%%)%s",
                mission.key,
                lo,
                hi,
                threshold,
                " [ongoing]" if mission.is_ongoing else "",
            )

        if not collections:
            logger.warning("no Landsat mission covers %s .. %s", start, end_iso)
            return ee.ImageCollection(ee.List([]))

        merged = collections[0]
        for collection in collections[1:]:
            merged = merged.merge(collection)
        return merged

    def landsat_plan(
        self, start: str, end: Optional[str] = None
    ) -> List[Tuple[str, str, str]]:
        end_iso = resolve_end_date(end)
        return [
            (m.key, lo, hi) for m, lo, hi in select_landsat_missions(start, end_iso)
        ]

    # ------------------------------------------------------------- Sentinel-2
    def harmonize_sentinel2(self):
        reflectance = list(S2_REFLECTANCE_BANDS)
        optical = list(SENTINEL2.optical)
        common = list(SENTINEL2.common)
        ee = _ee()

        def harmonize(image):
            scaled = image.select(reflectance).multiply(
                SENTINEL2.optical_scale[0]
            )
            optical_scaled = scaled.select(optical)

            # SCL: Scene Classification Layer
            scl = image.select("SCL")
            cloud_free = (
                scl.neq(3)
                .And(scl.neq(8))
                .And(scl.neq(9))
                .And(scl.neq(10))
                .And(scl.neq(11))
            )

            # QA60: legacy cloud bitmask
            qa60 = image.select("QA60")
            cloud_free = cloud_free.And(
                qa60.bitwiseAnd(S2_QA60_OPAQUE)
                .eq(0)
                .And(qa60.bitwiseAnd(S2_QA60_CIRRUS).eq(0))
            )

            # MSK_CLDPRB: cloud probability from SEN2COR (0-100)
            try:
                band_names_list = image.bandNames()
                has_cldprb = band_names_list.contains("MSK_CLDPRB")
                cld_prb = ee.Image(
                    ee.Algorithms.If(
                        has_cldprb,
                        image.select("MSK_CLDPRB"),
                        ee.Image(0).rename("MSK_CLDPRB"),
                    )
                )
                cloud_free = cloud_free.And(cld_prb.lt(S2_CLD_PRB_HIGH))
            except Exception:
                pass

            return (
                optical_scaled.updateMask(cloud_free)
                .rename(common)
                .copyProperties(
                    image,
                    [
                        "system:time_start",
                        "system:time_end",
                        "CLOUDY_PIXEL_PERCENTAGE",
                        "MGRS_TILE",
                    ],
                )
                .set(
                    "mission",
                    "S2",
                    "collection",
                    SENTINEL2.collection,
                    "sensor",
                    "sentinel2",
                )
            )

        return harmonize

    def sentinel2_collection(
        self,
        start: str,
        end: Optional[str] = None,
        cloud_threshold: Optional[float] = None,
        deduplicate: bool = True,
    ):
        ee = _ee()
        end_iso = resolve_end_date(end)

        window = sentinel2_window(start, end_iso)
        if window is None:
            logger.warning(
                "Sentinel-2 has no data in %s .. %s (mission starts %s)",
                start,
                end_iso,
                SENTINEL2.start,
            )
            return ee.ImageCollection(ee.List([]))

        lo, hi = window
        if lo != start:
            logger.warning("Sentinel-2 window clipped from %s to %s", start, lo)

        threshold = (
            self.config.get("processing.cloud_threshold", 20)
            if cloud_threshold is None
            else cloud_threshold
        )
        collection = (
            ee.ImageCollection(SENTINEL2.collection)
            .filterBounds(self.aoi)
            .filterDate(lo, hi)
            .filter(ee.Filter.lt(SENTINEL2.cloud_property, threshold))
            .map(self.harmonize_sentinel2())
        )
        if deduplicate:
            collection = ee.ImageCollection(
                collection.distinct("system:time_start")
            )
        return collection

    # ----------------------------------------------------------- Air quality
    def air_quality_collection(
        self,
        product: str,
        start: str,
        end: Optional[str] = None,
        min_qa: float = 0.5,
    ):
        ee = _ee()
        end_iso = resolve_end_date(end)
        spec = AIR_QUALITY[product]
        window = air_quality_window(start, end_iso, product)
        if window is None:
            logger.warning(
                "%s has no data in %s .. %s (starts %s)",
                product,
                start,
                end_iso,
                spec["start"],
            )
            return ee.ImageCollection(ee.List([]))
        lo, hi = window
        if lo != start:
            logger.warning(
                "%s window clipped from %s to %s", product, start, lo
            )

        return (
            ee.ImageCollection(spec["collection"])
            .select([spec["band"]], ["value"])
            .filterBounds(self.aoi)
            .filterDate(lo, hi)
            .filter(ee.Filter.gte(spec["qa_band"], min_qa))
            .set(
                "product",
                product,
                "units",
                spec["units"],
                "sensor",
                "sentinel5p",
            )
        )

    # ---------------------------------------------------------- Composites
    @staticmethod
    def reducer_for(name: str):
        ee = _ee()
        name = (name or "median").lower()
        if name not in REDUCERS:
            raise ValueError(
                f"unsupported reducer {name!r}; choose from {REDUCERS}"
            )
        return getattr(ee.Reducer, name)()

    def composite(
        self,
        collection,
        reducer: Optional[str] = None,
        season: Optional[str] = None,
    ):
        ee = _ee()
        if season:
            months = self.config.get(f"temporal.seasons.{season}")
            if not months:
                raise KeyError(f"unknown season {season!r}")

            months_sorted = sorted(int(m) for m in months)
            is_wraparound = (
                len(months_sorted) >= 2
                and months_sorted[0] == 1
                and months_sorted[-1] == 12
                and (months_sorted[-1] - months_sorted[0]) >= 11
                and len(months_sorted) < 12
            )

            if is_wraparound:
                low_range = [m for m in months_sorted if m <= 6]
                high_range = [m for m in months_sorted if m >= 7]
                filt_low = ee.Filter.calendarRange(
                    min(low_range), max(low_range), "month"
                )
                filt_high = ee.Filter.calendarRange(
                    min(high_range), max(high_range), "month"
                )
                collection = collection.filter(
                    ee.Filter.Or(filt_low, filt_high)
                )
            elif len(months_sorted) == 1:
                collection = collection.filter(
                    ee.Filter.calendarRange(
                        months_sorted[0], months_sorted[0], "month"
                    )
                )
            else:
                collection = collection.filter(
                    ee.Filter.calendarRange(
                        months_sorted[0], months_sorted[-1], "month"
                    )
                )

        name = reducer or self.config.get(
            "processing.default_reducer", "median"
        )
        return collection.reduce(self.reducer_for(name))

    def annual_composites(
        self,
        collection,
        start_year: int,
        end_year: int,
        reducer: Optional[str] = None,
        season: Optional[str] = None,
        rolling_days_fallback: int = 180,
    ) -> dict:
        """One composite per calendar year.

        FIX: Uses filterDate() instead of calendarRange("year") which is
        invalid.
        """
        ee = _ee()
        out = {}
        current_year = datetime.now(timezone.utc).year
        today = today_iso()

        for year in range(start_year, end_year + 1):
            year_start = f"{year}-01-01"
            year_end = f"{year + 1}-01-01"
            year_col = collection.filterDate(year_start, year_end)
            count = year_col.size().getInfo()

            fallback_mode = "none"
            composite_start = year_start
            composite_end = year_end

            # Attempt 1: seasonal filter on the year
            composite = None
            if count and season:
                try:
                    seasonal_composite = self.composite(
                        year_col, reducer=reducer, season=season
                    )
                    _ = seasonal_composite.bandNames().size().getInfo()
                    seasonal_count = self._season_scene_count(
                        year_col, season
                    )
                    if seasonal_count > 0:
                        composite = seasonal_composite
                        count = seasonal_count
                        fallback_mode = f"season_{season}"
                    else:
                        composite = None
                except Exception as exc:
                    logger.debug(
                        "%s season composite failed, falling back: %s",
                        year,
                        exc,
                    )
                    composite = None

            # Attempt 2: If seasonal returned 0 or no season requested, use full year
            if composite is None and count:
                composite = self.composite(
                    year_col, reducer=reducer, season=None
                )
                fallback_mode = "annual"

            # Attempt 3: year-to-date for the current year
            if composite is None and year == current_year:
                ytd = collection.filterDate(f"{year}-01-01", today)
                ytd_count = ytd.size().getInfo()
                if ytd_count:
                    composite = self.composite(
                        ytd, reducer=reducer, season=None
                    )
                    count = ytd_count
                    fallback_mode = "year_to_date"
                    composite_end = today
                    logger.info(
                        "%s: using year-to-date fallback (%s scenes to %s)",
                        year,
                        ytd_count,
                        today,
                    )

            # Attempt 4: rolling window from today
            if composite is None and year == current_year:
                back = (
                    datetime.now(timezone.utc)
                    - timedelta(days=rolling_days_fallback)
                ).strftime("%Y-%m-%d")
                rolling = collection.filterDate(back, today)
                rc = rolling.size().getInfo()
                if rc:
                    composite = self.composite(
                        rolling, reducer=reducer, season=None
                    )
                    count = rc
                    fallback_mode = f"rolling_{rolling_days_fallback}d"
                    composite_start = back
                    composite_end = today
                    logger.info(
                        "%s: using rolling-%dd fallback (%s scenes, %s -> %s)",
                        year,
                        rolling_days_fallback,
                        rc,
                        back,
                        today,
                    )

            if composite is None:
                logger.warning("no scenes in %s -- skipping", year)
                continue

            try:
                names = composite.bandNames().getInfo()
                composite = composite.rename(
                    [b.split("_")[0] for b in names]
                )
            except Exception as exc:
                logger.warning(
                    "could not rename composite bands for %s: %s", year, exc
                )

            out[year] = composite.set(
                "year",
                year,
                "n_scenes",
                count,
                "season",
                season or "all",
                "fallback_mode",
                fallback_mode,
                "composite_start",
                composite_start,
                "composite_end",
                composite_end,
            )
            logger.info(
                "%s composite built from %s scene(s) [mode=%s]",
                year,
                count,
                fallback_mode,
            )

        return out

    def _season_scene_count(self, year_col, season: str) -> int:
        """Count scenes in a season-filtered collection (server call)."""
        ee = _ee()
        months = self.config.get(f"temporal.seasons.{season}")
        if not months:
            return 0

        months_sorted = sorted(int(m) for m in months)
        is_wraparound = (
            len(months_sorted) >= 2
            and months_sorted[0] == 1
            and months_sorted[-1] == 12
            and (months_sorted[-1] - months_sorted[0]) >= 11
            and len(months_sorted) < 12
        )

        if is_wraparound:
            low_range = [m for m in months_sorted if m <= 6]
            high_range = [m for m in months_sorted if m >= 7]
            filt_low = ee.Filter.calendarRange(
                min(low_range), max(low_range), "month"
            )
            filt_high = ee.Filter.calendarRange(
                min(high_range), max(high_range), "month"
            )
            filtered = year_col.filter(ee.Filter.Or(filt_low, filt_high))
        elif len(months_sorted) == 1:
            filtered = year_col.filter(
                ee.Filter.calendarRange(
                    months_sorted[0], months_sorted[0], "month"
                )
            )
        else:
            filtered = year_col.filter(
                ee.Filter.calendarRange(
                    months_sorted[0], months_sorted[-1], "month"
                )
            )
        return filtered.size().getInfo()

    def monthly_composites(
        self,
        collection,
        year: int,
        reducer: Optional[str] = None,
    ) -> dict:
        """One composite per month for the given year.

        FIX: Uses filterDate() for year filtering; calendarRange only for month.
        """
        ee = _ee()
        out = {}
        now = datetime.now(timezone.utc)

        for month in range(1, 13):
            if year == now.year and month > now.month:
                continue

            month_col = collection.filterDate(
                f"{year}-01-01", f"{year + 1}-01-01"
            ).filter(ee.Filter.calendarRange(month, month, "month"))
            count = month_col.size().getInfo()
            if not count:
                logger.debug("no scenes in %s-%02d", year, month)
                continue

            composite = self.composite(month_col, reducer=reducer, season=None)
            try:
                names = composite.bandNames().getInfo()
                composite = composite.rename(
                    [b.split("_")[0] for b in names]
                )
            except Exception as exc:
                logger.warning(
                    "could not rename bands for %s-%02d: %s",
                    year,
                    month,
                    exc,
                )

            out[month] = composite.set(
                "year", year, "month", month, "n_scenes", count
            )
        return out

    def latest_scene_info(
        self,
        collection,
        cloud_property: str = "CLOUD_COVER",
    ) -> Optional[Dict]:
        ee = _ee()
        size = collection.size().getInfo()
        if not size:
            return None

        latest = collection.sort("system:time_start", False).first()
        try:
            props = latest.toDictionary(
                [
                    "system:index",
                    "system:time_start",
                    cloud_property,
                    "mission",
                    "collection",
                    "sensor",
                ]
            ).getInfo()
        except Exception:
            props = latest.toDictionary().getInfo()

        ts_ms = props.get("system:time_start")
        if ts_ms:
            dt = datetime.fromtimestamp(ts_ms / 1000, tz=timezone.utc)
            iso = dt.strftime("%Y-%m-%d %H:%M:%S UTC")
            age_days = (datetime.now(timezone.utc) - dt).days
        else:
            iso, age_days = None, None

        return {
            "collection_size": size,
            "scene_id": props.get("system:index"),
            "acquisition_time_utc": iso,
            "cloud_cover": props.get(cloud_property),
            "mission": props.get("mission"),
            "sensor": props.get("sensor"),
            "age_days": age_days,
        }

    def add_indices(self, image):
        return SpectralIndices.add_all(image)

    def add_terrain(self, image):
        ee = _ee()
        dem = ee.Image(DEM_COLLECTION).clip(self.aoi)
        slope = ee.Terrain.slope(dem)
        aspect = ee.Terrain.aspect(dem).multiply(3.141592653589793 / 180.0)
        terrain = (
            dem.rename("elevation")
            .addBands(slope.rename("slope"))
            .addBands(aspect.sin().rename("aspect_sin"))
            .addBands(aspect.cos().rename("aspect_cos"))
        )
        return image.addBands(terrain)

    def build_feature_stack(self, composite, include_terrain: bool = True):
        available = composite.bandNames().getInfo()
        missing = [b for b in CORE_BANDS if b not in available]
        if missing:
            raise KeyError(
                f"composite is missing core bands {missing}; "
                f"available: {available}."
            )
        stack = self.add_indices(composite)
        if include_terrain:
            stack = self.add_terrain(stack)
        return stack

    def feature_bands(self, stack) -> List[str]:
        return list(stack.bandNames().getInfo())

    def availability(
        self, start: str, end: Optional[str] = None
    ) -> dict:
        ee = _ee()
        end_iso = resolve_end_date(end)
        report = {}

        def summarise(label: str, collection) -> None:
            count = collection.size().getInfo()
            entry = {"count": count}
            if count:
                first = collection.sort("system:time_start").first()
                last = collection.sort("system:time_start", False).first()
                entry["first"] = (
                    ee.Date(first.get("system:time_start"))
                    .format("YYYY-MM-dd")
                    .getInfo()
                )
                entry["last"] = (
                    ee.Date(last.get("system:time_start"))
                    .format("YYYY-MM-dd")
                    .getInfo()
                )
            report[label] = entry

        for mission, lo, hi in select_landsat_missions(start, end_iso):
            summarise(
                mission.key,
                ee.ImageCollection(mission.collection)
                .filterBounds(self.aoi)
                .filterDate(lo, hi),
            )
        window = sentinel2_window(start, end_iso)
        if window:
            summarise(
                "S2",
                ee.ImageCollection(SENTINEL2.collection)
                .filterBounds(self.aoi)
                .filterDate(*window),
            )
        for product, spec in AIR_QUALITY.items():
            window = air_quality_window(start, end_iso, product)
            if window:
                summarise(
                    product,
                    ee.ImageCollection(spec["collection"])
                    .filterBounds(self.aoi)
                    .filterDate(*window),
                )
        return report