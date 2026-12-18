"""Run configuration: what to process, and whether that request is coherent.

Three execution modes:

``test``        a couple of recent years, no downloads, no exports
``historical``  the full archive, downloads on request
``update``      only the period after the most recent registered product

The original control panel validated theme dependencies but had no way to
express "Landsat cannot give me 1990 data" or "Sentinel-5P does not exist before
2018"; those silently produced empty collections.  :meth:`RunPlan.validate`
checks the requested window against real sensor availability and reports what
will actually be processed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from .sensors import (
    AIR_QUALITY,
    SENTINEL2,
    air_quality_window,
    select_landsat_missions,
    sentinel2_window,
)

logger = logging.getLogger(__name__)

MODES = ("test", "historical", "update")

THEME_DEPENDENCIES = {
    "lulc_change": ("lulc",),
    "urban_expansion": ("lulc",),
    "uhi": ("lst", "lulc"),
    "uhi_hotspots": ("uhi",),
    "environmental_pressure": ("lst", "lulc"),
    "vegetation": (),
    "time_series": (),
    "air_quality_hotspots": ("air_quality",),
}


@dataclass
class RunPlan:
    """What this run will do."""

    mode: str = "test"
    start_year: int = 2020
    end_year: int = 2024
    sensors: Dict[str, bool] = field(default_factory=lambda: {
        "landsat": True, "sentinel2": True, "air_quality": True,
    })
    themes: Dict[str, bool] = field(default_factory=lambda: {
        "satellite_composites": True,
        "lulc": True,
        "lulc_change": False,
        "urban_expansion": False,
        "vegetation": True,
        "lst": True,
        "uhi": True,
        "uhi_hotspots": False,
        "air_quality": False,
        "air_quality_hotspots": False,
        "environmental_pressure": False,
        "time_series": False,
    })
    cloud_threshold: float = 20.0
    reducer: str = "median"
    season: Optional[str] = "dry"
    download_local: bool = False
    export_drive: bool = False
    generate_reports: bool = False
    save_figures: bool = False
    show_maps: bool = True
    exclude_l7_slc_off: bool = False
    run_validation: bool = True

    # -- factories ---------------------------------------------------------- #
    @classmethod
    def test(cls) -> "RunPlan":
        return cls(mode="test", start_year=2022, end_year=2023,
                   download_local=False, export_drive=False, generate_reports=False)

    @classmethod
    def historical(cls, start_year: int = 1995, end_year: Optional[int] = None) -> "RunPlan":
        end_year = end_year or datetime.now().year
        return cls(
            mode="historical",
            start_year=start_year,
            end_year=end_year,
            themes={
                "satellite_composites": True, "lulc": True, "lulc_change": True,
                "urban_expansion": True, "vegetation": True, "lst": True,
                "uhi": True, "uhi_hotspots": True, "air_quality": True,
                "air_quality_hotspots": True, "environmental_pressure": True,
                "time_series": True,
            },
            download_local=True,
            export_drive=False,
            generate_reports=True,
        )

    @classmethod
    def update(cls, start_year: int, end_year: Optional[int] = None) -> "RunPlan":
        return cls(mode="update", start_year=start_year,
                   end_year=end_year or datetime.now().year,
                   download_local=True, generate_reports=True)

    # -- enabled views ------------------------------------------------------ #
    @property
    def enabled_themes(self) -> List[str]:
        return [k for k, v in self.themes.items() if v]

    @property
    def enabled_sensors(self) -> List[str]:
        return [k for k, v in self.sensors.items() if v]

    # -- validation --------------------------------------------------------- #
    def validate(self, config=None) -> Tuple[List[str], List[str]]:
        """Return ``(errors, warnings)``.  Errors mean do not run."""
        errors: List[str] = []
        warnings: List[str] = []

        if self.mode not in MODES:
            errors.append(f"unknown mode {self.mode!r}; choose from {MODES}")
        if self.start_year > self.end_year:
            errors.append(f"start_year {self.start_year} is after end_year {self.end_year}")

        start = f"{self.start_year}-01-01"
        end = f"{self.end_year + 1}-01-01"

        for theme, requires in THEME_DEPENDENCIES.items():
            if not self.themes.get(theme):
                continue
            missing = [r for r in requires if not self.themes.get(r)]
            if missing:
                errors.append(f"theme '{theme}' requires {', '.join(missing)}, which are disabled")

        if self.themes.get("uhi_hotspots") and not self.themes.get("uhi"):
            errors.append("theme 'uhi_hotspots' requires 'uhi'")

        if self.sensors.get("landsat") and not select_landsat_missions(start, end):
            errors.append(
                f"no Landsat mission covers {self.start_year}-{self.end_year}"
            )

        if self.sensors.get("sentinel2"):
            window = sentinel2_window(start, end)
            if window is None:
                warnings.append(
                    f"Sentinel-2 starts {SENTINEL2.start[:4]}; nothing available for "
                    f"{self.start_year}-{self.end_year}"
                )
            elif window[0] != start:
                warnings.append(
                    f"Sentinel-2 window will be clipped to start {window[0][:10]}"
                )

        if self.sensors.get("air_quality") or self.themes.get("air_quality"):
            windows = {p: air_quality_window(start, end, p) for p in AIR_QUALITY}
            if not any(windows.values()):
                warnings.append(
                    "Sentinel-5P data starts 2018-07-10; air quality themes will produce nothing"
                )

        if self.start_year < 2004 and not self.exclude_l7_slc_off:
            warnings.append(
                "the window includes Landsat 7 scenes after the 2003-05-31 SLC failure, "
                "which lose ~22% of each scene. Set exclude_l7_slc_off=True for area statistics."
            )

        if self.export_drive and config is not None and not config.get("storage.drive.enabled", False):
            warnings.append(
                "export_drive is set but storage.drive.enabled is false; Drive export will be refused"
            )

        if self.mode == "update" and config is not None:
            from .storage import ProductCatalog

            catalog = ProductCatalog(config.project_root, config)
            latest = catalog.latest_end_date("landsat")
            if latest is None:
                warnings.append(
                    "no Landsat products are registered yet; run a historical pass first, "
                    "otherwise UPDATE mode has nothing to extend"
                )
            elif latest >= f"{self.end_year}-12-31":
                warnings.append(
                    f"latest registered Landsat product already ends {latest}; "
                    "there may be nothing new to process"
                )

        years = self.end_year - self.start_year + 1
        if years > 12 and self.mode == "test":
            warnings.append(f"test mode spans {years} years, which is not a quick test")
        if years > 25:
            warnings.append(
                f"{years} years x multiple sensors is a multi-hour run; "
                "check scene availability first"
            )

        for error in errors:
            logger.error("plan: %s", error)
        for warning in warnings:
            logger.warning("plan: %s", warning)
        return errors, warnings

    # -- reporting ---------------------------------------------------------- #
    def coverage(self) -> List[Dict[str, str]]:
        """Which missions/products will actually be queried, with real windows."""
        start = f"{self.start_year}-01-01"
        end = f"{self.end_year + 1}-01-01"
        rows: List[Dict[str, str]] = []

        if self.sensors.get("landsat"):
            for mission, lo, hi in select_landsat_missions(start, end):
                rows.append({"source": mission.label, "collection": mission.collection,
                             "from": lo, "to": hi})
        if self.sensors.get("sentinel2"):
            window = sentinel2_window(start, end)
            if window:
                rows.append({"source": SENTINEL2.label, "collection": SENTINEL2.collection,
                             "from": window[0], "to": window[1]})
        if self.sensors.get("air_quality"):
            for product in AIR_QUALITY:
                window = air_quality_window(start, end, product)
                if window:
                    rows.append({"source": f"Sentinel-5P {product}",
                                 "collection": str(AIR_QUALITY[product]["collection"]),
                                 "from": window[0], "to": window[1]})
        return rows

    def as_text(self) -> str:
        import pandas as pd

        errors, warnings = self.validate()
        lines = [
            "=" * 78,
            "RUN PLAN",
            "=" * 78,
            f"mode             : {self.mode}",
            f"period           : {self.start_year} - {self.end_year} "
            f"({self.end_year - self.start_year + 1} years)",
            f"season           : {self.season or 'all'}",
            f"cloud threshold  : {self.cloud_threshold}%",
            f"reducer          : {self.reducer}",
            f"sensors          : {', '.join(self.enabled_sensors) or 'none'}",
            f"themes           : {', '.join(self.enabled_themes) or 'none'}",
            f"local download   : {self.download_local}",
            f"drive export     : {self.export_drive}",
            f"reports          : {self.generate_reports}",
            "-" * 78,
        ]
        coverage = pd.DataFrame(self.coverage())
        if coverage.empty:
            lines.append("no data source covers the requested period")
        else:
            lines.append(coverage.to_string(index=False))
        if errors:
            lines += ["-" * 78, "ERRORS (fix before running):"] + [f"  x {e}" for e in errors]
        if warnings:
            lines += ["-" * 78, "WARNINGS:"] + [f"  ! {w}" for w in warnings]
        lines.append("=" * 78)
        return "\n".join(lines)
