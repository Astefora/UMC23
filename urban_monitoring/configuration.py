"""Configuration loading and validation.

Design notes
------------
The original notebook had two defects that are fixed here:

1. ``Configuration.get()`` stripped the leading key of every dotted path
   (``keys = keys[1:]``) while the YAML files *also* carry that key at the top
   level.  ``get('storage.drive.enabled')`` therefore always returned ``None``
   and ``config/storage.yaml`` was silently inert.  This implementation does a
   plain full-path walk with no stripping, so every dotted path resolves
   against the file as written.

2. ``self.config_dir.mkdir(exist_ok=True)`` raised ``FileNotFoundError`` on a
   fresh project directory because the parent did not exist.  All directory
   creation here uses ``parents=True``.

Project root resolution order:

1. explicit ``project_root`` argument
2. ``URBAN_PROJECT_ROOT`` environment variable
3. ``$PWD`` if it looks like a project root
4. walk up from this file to the directory containing ``config/``

Nothing is hard-coded to a Windows path.
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional

import yaml

from .version import __version__


class ConfigurationError(RuntimeError):
    """Raised when a configuration file is missing required keys or is invalid."""


# --------------------------------------------------------------------------- #
# Defaults
# --------------------------------------------------------------------------- #
# Keys here mirror config/*.yaml exactly, so get() needs no key rewriting.

DEFAULT_MAIN: Dict[str, Any] = {
    "project": {
        "name": "Addis Ababa Urban Dynamics Monitoring",
        "version": __version__,
        "study_area": "Addis Ababa, Ethiopia",
    },
    "gee": {
        # Cloud project used for quota/billing. Leave null to let the Earth
        # Engine client fall back to its default project.
        "project": None,
    },
    "aoi": {
        "path": "data/Addis_Ababa.shp",
        "crs": "EPSG:4326",
        "projected_crs": "EPSG:32637",
        "expected_bounds": {"min_lon": 38.4, "max_lon": 39.1, "min_lat": 8.7, "max_lat": 9.3},
    },
    "processing": {
        "cloud_threshold": 20,
        "default_reducer": "median",
        "scale": 30,
        "max_pixels": 1_000_000_000,
    },
    "analysis": {
        "lulc_classifier": "RandomForest",
        "rf_trees": 200,
        "validation_split": 0.3,
        # Reference data drives the classifier. 'file' reads data/reference/,
        # 'worldcover' samples ESA WorldCover 2021 inside the AOI.
        "reference_source": "worldcover",
        "reference_path": "data/reference/training_points.gpkg",
        "reference_class_field": "class",
        "min_samples_per_class": 100,
        "worldcover": {
            "collection": "ESA/WorldCover/v200",
            "class_map": {
                10: 2,   # Tree cover        -> Forest/Dense Vegetation
                20: 4,   # Shrubland         -> Grassland
                30: 4,   # Grassland         -> Grassland
                40: 3,   # Cropland          -> Cropland
                50: 2,   # Mosaic vegetation -> Forest/Dense Vegetation
                60: 4,   # Sparse vegetation -> Grassland
                70: 5,   # Mangroves         -> Bare Land
                80: 5,   # Bare/sparse       -> Bare Land
                90: 5,   # Snow/ice          -> Bare Land
                100: 3,  # Cropland mosaic   -> Cropland
                110: 5,  # Mosaic cropland   -> Bare Land
            },
        },
    },
    "environmental_pressure": {
        # Expert judgement, not fitted parameters. The weights must sum to 1.0;
        # they are renormalised over whichever indicators are actually supplied.
        # See urban_monitoring.pressure.sensitivity() before ranking places.
        "weights": {
            "lst": 0.20,
            "uhi": 0.15,
            "ndbi": 0.15,
            "no2": 0.15,
            "co": 0.10,
            "aerosol": 0.10,
            "ndvi_loss": 0.15,
        },
        "normalisation_percentiles": [2, 98],
    },
    "temporal": {
        "compositing_periods": ["annual", "seasonal", "monthly"],
        "seasons": {
            "dry": [11, 12, 1, 2],
            "small_rains": [3, 4, 5],
            "wet": [6, 7, 8, 9],
            "short_dry": [10],
        },
        "preferred_season": "dry",
    },
    "export": {
        "scale": 30,
        "crs": "EPSG:32637",
        "max_pixels": 1_000_000_000,
        "file_format": "GeoTIFF",
    },
    "logging": {
        "level": "INFO",
        "file": "outputs/logs/run.log",
    },
}

DEFAULT_CLASSES: Dict[str, Any] = {
    "lulc_classes": {
        1: {"name": "Built-up", "color": "#FF0000", "urban": True},
        2: {"name": "Forest/Dense Vegetation", "color": "#006400", "urban": False},
        3: {"name": "Cropland", "color": "#FFFF00", "urban": False},
        4: {"name": "Grassland", "color": "#90EE90", "urban": False},
        5: {"name": "Bare Land", "color": "#D2B48C", "urban": False},
        6: {"name": "Water", "color": "#0000FF", "urban": False},
    }
}

DEFAULT_STORAGE: Dict[str, Any] = {
    "storage": {
        "local": {
            "enabled": True,
            "base_path": "outputs",
            "structure": {
                "satellite": "satellite",
                "lulc": "lulc",
                "lst": "lst",
                "uhi": "uhi",
                "air_quality": "air_quality",
                "environmental_pressure": "environmental_pressure",
                "reports": "reports",
                "figures": "figures",
                "metadata": "metadata",
                "logs": "logs",
            },
        },
        "drive": {
            # Off by default: Drive export must be an explicit, deliberate act.
            "enabled": False,
            "folder": "Addis_Ababa_Urban_Monitoring",
            "confirm_reexport": True,
        },
        "catalog": {"path": "metadata/catalog.sqlite"},
    }
}

DEFAULT_SENSORS: Dict[str, Any] = {
    "sensors": {
        "landsat": {"start_year": 1984, "tiers": ["T1"]},
        "sentinel2": {"start_year": 2015},
        "air_quality": {"start_year": 2018},
    }
}


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> Dict[str, Any]:
    """Recursively merge ``override`` onto a copy of ``base``."""
    out = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _looks_like_project_root(path: Path) -> bool:
    return (path / "config").is_dir() or (path / "data").is_dir() or (path / "urban_monitoring").is_dir()


def resolve_project_root(explicit: Optional[os.PathLike | str] = None) -> Path:
    """Resolve the project root without any hard-coded absolute path."""
    if explicit is not None:
        return Path(explicit).expanduser().resolve()

    env = os.environ.get("URBAN_PROJECT_ROOT")
    if env:
        return Path(env).expanduser().resolve()

    cwd = Path.cwd().resolve()
    if _looks_like_project_root(cwd):
        return cwd

    here = Path(__file__).resolve().parent
    for parent in [here, *here.parents]:
        if _looks_like_project_root(parent):
            return parent

    return cwd


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass
class LULCClass:
    value: int
    name: str
    color: str
    urban: bool = False


class Configuration:
    """Central configuration manager.

    Dotted paths resolve against the YAML files exactly as written::

        cfg.get('storage.drive.enabled')      # from storage.yaml
        cfg.get('analysis.rf_trees')          # from config.yaml
        cfg.get('lulc_classes.1.name')        # from classes.yaml
        cfg.get('sensors.landsat.start_year') # from sensors.yaml

    A leading ``main.`` is accepted as an alias for the root of config.yaml.
    """

    #: Maps file -> default document.
    FILES = {
        "config.yaml": DEFAULT_MAIN,
        "classes.yaml": DEFAULT_CLASSES,
        "storage.yaml": DEFAULT_STORAGE,
        "sensors.yaml": DEFAULT_SENSORS,
    }

    def __init__(self, project_root: Optional[os.PathLike | str] = None, create: bool = True):
        self.project_root = resolve_project_root(project_root)
        self.config_dir = self.project_root / "config"
        if create:
            self.config_dir.mkdir(parents=True, exist_ok=True)

        self.documents: Dict[str, Dict[str, Any]] = {}
        self.loaded_from: Dict[str, str] = {}

    # -- loading ------------------------------------------------------------ #
    def load_all(self) -> "Configuration":
        for filename, default in self.FILES.items():
            self.documents[filename] = self._load_or_create(filename, default)
        self._apply_environment_overrides()
        self.validate()
        return self

    def _load_or_create(self, filename: str, default: Mapping[str, Any]) -> Dict[str, Any]:
        path = self.config_dir / filename
        if not path.exists():
            if self.config_dir.exists():
                path.write_text(
                    f"# Auto-generated defaults for {filename}\n"
                    + yaml.safe_dump(dict(default), sort_keys=False),
                    encoding="utf-8",
                )
                self.loaded_from[filename] = "created-from-defaults"
            else:
                self.loaded_from[filename] = "in-memory-defaults"
            return copy.deepcopy(dict(default))

        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as exc:
            raise ConfigurationError(f"{filename} is not valid YAML: {exc}") from exc

        if not isinstance(raw, dict):
            raise ConfigurationError(f"{filename} must contain a mapping at the top level")

        self.loaded_from[filename] = str(path)
        # Defaults fill gaps so a partial user file never produces missing keys.
        return deep_merge(default, raw)

    def _apply_environment_overrides(self) -> None:
        env = os.environ.get("URBAN_GEE_PROJECT")
        if env:
            self.documents["config.yaml"]["gee"]["project"] = env
        threshold = os.environ.get("URBAN_CLOUD_THRESHOLD")
        if threshold:
            self.documents["config.yaml"]["processing"]["cloud_threshold"] = float(threshold)

    # -- access ------------------------------------------------------------- #
    def get(self, path: str, default: Any = None) -> Any:
        """Resolve a dotted path across all loaded documents.

        Numeric path segments match integer dict keys, so
        ``lulc_classes.1.name`` works.
        """
        if not path:
            return default

        segments = path.split(".")
        if segments[0] == "main":
            segments = segments[1:]

        candidates: Iterable[Dict[str, Any]] = (
            [self.documents["config.yaml"]]
            if segments and segments[0] in ("project", "gee", "aoi", "processing", "analysis", "temporal", "export", "logging")
            else self.documents.values()
        )

        for document in candidates:
            node: Any = document
            for segment in segments:
                if not isinstance(node, Mapping):
                    node = None
                    break
                if segment in node:
                    node = node[segment]
                elif segment.isdigit() and int(segment) in node:
                    node = node[int(segment)]
                else:
                    node = None
                    break
            if node is not None:
                return node
        return default

    def require(self, path: str) -> Any:
        value = self.get(path, _MISSING)
        if value is _MISSING:
            raise ConfigurationError(f"required configuration key missing: {path}")
        return value

    def set(self, path: str, value: Any) -> None:
        """Set a value at runtime (not persisted)."""
        segments = path.split(".")
        doc = self.documents.setdefault("config.yaml", {})
        for segment in segments[:-1]:
            doc = doc.setdefault(segment, {})
        doc[segments[-1]] = value

    # -- typed views -------------------------------------------------------- #
    @property
    def lulc_classes(self) -> Dict[int, LULCClass]:
        raw = self.get("lulc_classes", {}) or {}
        out: Dict[int, LULCClass] = {}
        for key, spec in raw.items():
            value = int(key)
            if isinstance(spec, Mapping):
                out[value] = LULCClass(
                    value=value,
                    name=str(spec.get("name", f"Class {value}")),
                    color=str(spec.get("color", "#808080")),
                    urban=bool(spec.get("urban", value == 1)),
                )
            else:
                out[value] = LULCClass(value=value, name=str(spec), color="#808080")
        return dict(sorted(out.items()))

    @property
    def class_values(self) -> list[int]:
        return list(self.lulc_classes.keys())

    @property
    def class_names(self) -> list[str]:
        return [c.name for c in self.lulc_classes.values()]

    @property
    def class_palette(self) -> list[str]:
        return [c.color for c in self.lulc_classes.values()]

    @property
    def urban_class_value(self) -> int:
        for cls in self.lulc_classes.values():
            if cls.urban:
                return cls.value
        return 1

    @property
    def rural_class_values(self) -> list[int]:
        """Non-urban vegetated classes used as the UHI rural reference."""
        return [c.value for c in self.lulc_classes.values() if not c.urban and c.value in (2, 3, 4)]

    # -- validation --------------------------------------------------------- #
    REQUIRED_KEYS = (
        "project.name",
        "processing.cloud_threshold",
        "processing.scale",
        "analysis.rf_trees",
        "analysis.validation_split",
        "storage.local.base_path",
        "lulc_classes",
    )

    def validate(self) -> list[str]:
        """Return a list of problems; empty list means the config is sound."""
        problems: list[str] = []

        for key in self.REQUIRED_KEYS:
            if self.get(key, _MISSING) is _MISSING:
                problems.append(f"missing required key: {key}")

        classes = self.lulc_classes
        if not classes:
            problems.append("lulc_classes is empty")
        else:
            values = sorted(classes)
            if values != list(range(values[0], values[0] + len(values))):
                problems.append(f"lulc class values are not contiguous: {values}")

        split = self.get("analysis.validation_split", 0.3)
        if not 0 < float(split) < 1:
            problems.append(f"analysis.validation_split must be in (0, 1), got {split}")

        threshold = float(self.get("processing.cloud_threshold", 20))
        if not 0 <= threshold <= 100:
            problems.append(f"processing.cloud_threshold must be 0-100, got {threshold}")

        reducer = self.get("processing.default_reducer")
        if reducer not in ("median", "mean", "min", "max", "mode"):
            problems.append(f"unsupported processing.default_reducer: {reducer}")

        weights = self.get("environmental_pressure.weights")
        if weights:
            total = sum(float(w) for w in weights.values())
            if abs(total - 1.0) > 1e-6:
                problems.append(f"environmental_pressure weights sum to {total}, expected 1.0")

        if problems:
            raise ConfigurationError("configuration invalid:\n  - " + "\n  - ".join(problems))
        return problems

    # -- paths -------------------------------------------------------------- #
    def output_dir(self, theme: Optional[str] = None) -> Path:
        base = self.project_root / str(self.get("storage.local.base_path", "outputs"))
        if theme:
            structure = self.get("storage.local.structure", {}) or {}
            base = base / str(structure.get(theme, theme))
        return base

    def ensure_output_dirs(self) -> Dict[str, Path]:
        structure = self.get("storage.local.structure", {}) or {}
        created: Dict[str, Path] = {}
        for theme, sub in structure.items():
            path = self.project_root / str(self.get("storage.local.base_path", "outputs")) / str(sub)
            path.mkdir(parents=True, exist_ok=True)
            created[theme] = path
        (self.project_root / str(self.get("storage.catalog.path", "metadata/catalog.sqlite"))).parent.mkdir(
            parents=True, exist_ok=True
        )
        return created

    def resolve(self, relative: os.PathLike | str) -> Path:
        """Resolve a config-relative path against the project root."""
        path = Path(relative).expanduser()
        return path if path.is_absolute() else self.project_root / path

    # -- reporting ---------------------------------------------------------- #
    def summary(self) -> str:
        lines = [
            "=" * 78,
            "CONFIGURATION",
            "=" * 78,
            f"project root      : {self.project_root}",
        ]
        for filename, source in self.loaded_from.items():
            lines.append(f"  {filename:<16}: {source}")
        lines += [
            "-" * 78,
            f"project           : {self.get('project.name')}",
            f"study area        : {self.get('project.study_area')}",
            f"version           : {self.get('project.version')}",
            f"cloud threshold   : {self.get('processing.cloud_threshold')}%",
            f"reducer / scale   : {self.get('processing.default_reducer')} / {self.get('processing.scale')} m",
            f"reference source  : {self.get('analysis.reference_source')}",
            f"RF trees          : {self.get('analysis.rf_trees')}",
            f"LULC classes      : {len(self.lulc_classes)}",
            f"drive export      : {'ENABLED' if self.get('storage.drive.enabled') else 'disabled'}",
            "=" * 78,
        ]
        return "\n".join(lines)


class _Missing:
    def __repr__(self) -> str:  # pragma: no cover - debug helper
        return "<missing>"


_MISSING = _Missing()
