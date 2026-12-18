"""System validation.

The original notebook told the user to run ``system_validator.validate_all()``
in two places -- step 3 of the usage guide and the closing banner -- but never
defined a ``SystemValidator`` class or a ``system_validator`` instance, so
following its own instructions raised ``NameError``.  This is that class.
"""

from __future__ import annotations

import importlib.util
import logging
import sys
import time
from dataclasses import dataclass, field
from typing import Callable, List

logger = logging.getLogger(__name__)

#: Packages the framework actually imports.  The original list marked
#: ``rasterio`` and ``fiona`` as required even though neither was used, and
#: ``check_environment()`` called ``sys.exit(1)`` on any miss -- so an unused
#: optional dependency killed the whole run.
REQUIRED_PACKAGES = (
    "ee", "geopandas", "shapely", "pyproj", "numpy", "pandas", "scipy",
    "sklearn", "yaml", "jinja2", "matplotlib",
)

OPTIONAL_PACKAGES = {
    "rasterio": "needed only for local GeoTIFF writes",
    "geemap": "needed only for interactive folium maps in the notebook",
    "pymannkendall": "trend tests are implemented in-package; this is a convenience",
    "seaborn": "plot styling only",
    "psutil": "memory reporting only",
}


@dataclass
class CheckResult:
    name: str
    status: str                      # PASS | FAIL | WARN | SKIP
    detail: str = ""
    elapsed: float = 0.0


@dataclass
class ValidationReport:
    results: List[CheckResult] = field(default_factory=list)
    total_elapsed: float = 0.0

    @property
    def passed(self) -> int:
        return sum(1 for r in self.results if r.status == "PASS")

    @property
    def failed(self) -> int:
        return sum(1 for r in self.results if r.status == "FAIL")

    @property
    def warnings(self) -> int:
        return sum(1 for r in self.results if r.status == "WARN")

    @property
    def ok(self) -> bool:
        return self.failed == 0

    def as_text(self) -> str:
        width = 78
        lines = ["=" * width, "SYSTEM VALIDATION", "=" * width]
        lines.append(f"{'check':<44}{'status':<8}{'time':>8}")
        lines.append("-" * width)
        for result in self.results:
            lines.append(f"{result.name:<44}{result.status:<8}{result.elapsed:>7.2f}s")
            if result.detail:
                for chunk in _wrap(result.detail, width - 6):
                    lines.append(f"      {chunk}")
        lines.append("-" * width)
        lines.append(
            f"{len(self.results)} checks: {self.passed} passed, {self.failed} failed, "
            f"{self.warnings} warnings, total {self.total_elapsed:.2f}s"
        )
        lines.append("=" * width)
        return "\n".join(lines)

    def as_frame(self):
        import pandas as pd

        return pd.DataFrame([vars(r) for r in self.results])


def _wrap(text: str, width: int) -> List[str]:
    words, lines, current = text.split(), [], ""
    for word in words:
        if len(current) + len(word) + 1 > width:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}".strip()
    if current:
        lines.append(current)
    return lines


class SystemValidator:
    """Run the pre-flight checks before committing to a long processing run."""

    def __init__(self, config, project_root=None, aoi=None, require_gee: bool = True):
        self.config = config
        self.project_root = project_root or config.project_root
        self.aoi = aoi
        self.require_gee = require_gee

    # -- runner ------------------------------------------------------------- #
    def run(self, name: str, fn: Callable[[], object]) -> CheckResult:
        start = time.time()
        try:
            outcome = fn()
        except Exception as exc:  # noqa: BLE001 - a failing check must not stop the run
            elapsed = time.time() - start
            logger.warning("%s FAILED: %s", name, exc)
            return CheckResult(name, "FAIL", f"{type(exc).__name__}: {exc}", elapsed)

        elapsed = time.time() - start
        if isinstance(outcome, tuple):
            status, detail = outcome
        elif outcome is True:
            status, detail = "PASS", ""
        elif outcome is False:
            status, detail = "FAIL", "check returned False"
        elif outcome is None:
            status, detail = "SKIP", "prerequisite unavailable"
        else:
            status, detail = "PASS", str(outcome)
        if status != "PASS":
            logger.warning("%s -> %s: %s", name, status, detail)
        return CheckResult(name, status, detail, elapsed)

    # -- checks ------------------------------------------------------------- #
    def check_python(self):
        version = sys.version_info
        if version < (3, 9):
            return "FAIL", f"Python {version.major}.{version.minor} is older than the 3.9 minimum"
        return f"Python {version.major}.{version.minor}.{version.micro}"

    def check_packages(self):
        missing = [p for p in REQUIRED_PACKAGES if importlib.util.find_spec(p) is None]
        if missing:
            return "FAIL", f"missing required packages: {', '.join(missing)}"
        absent = [f"{p} ({why})" for p, why in OPTIONAL_PACKAGES.items()
                  if importlib.util.find_spec(p) is None]
        if absent:
            return "WARN", "optional packages absent: " + "; ".join(absent)
        return "all required and optional packages present"

    def check_config(self):
        problems = []
        try:
            self.config.validate()
        except Exception as exc:  # noqa: BLE001
            return "FAIL", str(exc)
        for key in ("project.name", "processing.cloud_threshold", "analysis.rf_trees"):
            if self.config.get(key) is None:
                problems.append(key)
        if problems:
            return "FAIL", f"missing keys: {', '.join(problems)}"
        return f"{len(self.config.lulc_classes)} LULC classes, reference source " \
               f"'{self.config.get('analysis.reference_source')}'"

    def check_project_layout(self):
        created = self.config.ensure_output_dirs()
        missing = [name for name, path in created.items() if not path.exists()]
        if missing:
            return "FAIL", f"could not create: {', '.join(missing)}"
        return f"{len(created)} output directories under {self.config.get('storage.local.base_path')}"

    def check_gee_auth(self):
        if not self.require_gee:
            return None
        try:
            import ee
        except ImportError:
            return "FAIL", "earthengine-api not installed"
        try:
            ee.Initialize()
            return "initialised"
        except Exception as exc:  # noqa: BLE001
            return "FAIL", f"not initialised: {type(exc).__name__}"

    def check_gee_connection(self):
        if not self.require_gee:
            return None
        from .gee import verify_connection

        count = verify_connection()
        if count is None:
            return "FAIL", "probe query failed"
        return f"probe returned {count} image(s)"

    def check_aoi(self):
        if self.aoi is None:
            return "WARN", "no AOI supplied; boundary checks skipped"
        summary = self.aoi.summarise()
        detail = f"{summary.area_km2:,.2f} km2, {summary.features} feature(s)"
        if summary.warnings:
            return "WARN", detail + " | " + "; ".join(summary.warnings)
        return detail

    def check_aoi_file(self):
        path = self.config.resolve(self.config.get("aoi.path", ""))
        if not path.exists():
            return "FAIL", f"study area file not found: {path}"
        return f"present ({path.name})"

    def check_data_availability(self, start_year: int, end_year: int):
        if not self.require_gee:
            return None
        try:
            from .satellite import SatelliteProcessor
        except Exception as exc:  # noqa: BLE001
            return "FAIL", str(exc)
        geometry = getattr(self.aoi, "ee_geometry", None)
        if geometry is None:
            return None
        report = SatelliteProcessor(geometry, self.config).availability(
            f"{start_year}-01-01", f"{end_year + 1}-01-01"
        )
        empty = [k for k, v in report.items() if not v.get("count")]
        detail = ", ".join(f"{k}={v.get('count', 0)}" for k, v in report.items())
        if len(empty) == len(report):
            return "FAIL", f"no scenes anywhere: {detail}"
        if empty:
            return "WARN", f"no scenes for {', '.join(empty)} | {detail}"
        return detail

    def check_catalog(self):
        from .storage import ProductCatalog

        catalog = ProductCatalog(self.project_root, self.config)
        counts = catalog.counts()
        total = sum(counts.values())
        return f"{total} product(s) registered" + (f" ({counts})" if counts else "")

    # -- entry point -------------------------------------------------------- #
    def validate_all(self, start_year: int = 2020, end_year: int = 2024) -> ValidationReport:
        """Run every check and return a :class:`ValidationReport`.

        This is the method the original notebook's documentation told users to
        call.  It never exits the process: a failed pre-flight check should stop
        you from launching a multi-hour run, not terminate the kernel.
        """
        report = ValidationReport()
        start = time.time()

        checks = [
            ("Python version", self.check_python),
            ("Required packages", self.check_packages),
            ("Configuration", self.check_config),
            ("Output directory layout", self.check_project_layout),
            ("Study area file", self.check_aoi_file),
            ("Study area geometry", self.check_aoi),
            ("Earth Engine authentication", self.check_gee_auth),
            ("Earth Engine connection", self.check_gee_connection),
            ("Product catalogue", self.check_catalog),
        ]
        for name, fn in checks:
            report.results.append(self.run(name, fn))

        # Data availability only makes sense once GEE is up.
        gee_ready = all(
            r.status != "FAIL"
            for r in report.results
            if r.name.startswith("Earth Engine")
        )
        if gee_ready and self.aoi is not None:
            report.results.append(
                self.run("Scene availability", lambda: self.check_data_availability(start_year, end_year))
            )

        report.total_elapsed = time.time() - start
        print(report.as_text())
        if report.ok:
            logger.info("validation passed (%d checks)", len(report.results))
        else:
            logger.error("validation failed: %d failing check(s)", report.failed)
        return report
