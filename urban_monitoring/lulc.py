"""LULC classification, accuracy assessment and change detection.

The single most important change from the original notebook
-----------------------------------------------------------
The notebook built training data with
``ee.FeatureCollection.randomPoints(aoi, 100, seed=1).map(f.set('class', 1))``
-- labels attached to random coordinates, independent of the pixels beneath
them.  An equivalent sklearn experiment (6 classes, 17 features, 600 points,
labels unrelated to features) gives **overall accuracy 0.194 against a 0.167
random baseline and kappa +0.033**, and because the same generator also
produced the validation set, the reported confusion matrix compared the model
against noise.  Every downstream number -- class areas, transition matrix,
expansion rate, UHI urban/rural split, pressure weighting -- inherited that.

This module therefore refuses to train without reference data.  Two real
sources are supported:

* ``reference_source: file``      -- your own digitised points/polygons
* ``reference_source: worldcover`` -- ESA WorldCover v200 (2021), remapped to
  the project class scheme and sampled with equal counts per class

If neither is available, :class:`LULCClassifier` raises
:class:`ReferenceDataError` rather than silently producing meaningless
accuracy statistics.

WorldCover caveat, stated plainly: it is a 2021 snapshot.  Using it as
reference for a 1995 classification trains the model on contemporary land
cover, which is wrong for anything but recent epochs.  For historical epochs
you need epoch-specific reference data; :meth:`LULCClassifier.classify`
emits an explicit warning with the offset in years.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .sensors import WORLDCOVER_COLLECTION
from .satellite import _ee

logger = logging.getLogger(__name__)

#: Official ESA WorldCover v200 class code -> human label
WORLDCOVER_LABELS = {
    10: "Tree cover",
    20: "Shrubland",
    30: "Grassland",
    40: "Cropland",
    50: "Built-up",
    60: "Bare / sparse vegetation",
    70: "Snow and ice",
    80: "Permanent water bodies",
    90: "Herbaceous wetland",
    95: "Mangroves",
    100: "Moss and lichen",
}

REFERENCE_TEMPLATE_COLUMNS = ["geometry", "class", "source", "date", "notes"]


class ReferenceDataError(RuntimeError):
    """Raised when no usable reference data is available for training."""


# --------------------------------------------------------------------------- #
# Reference data
# --------------------------------------------------------------------------- #
class ReferenceData:
    """Reference (ground truth) samples for supervised classification."""

    def __init__(self, features, config, source: str, year: Optional[int] = None):
        self.features = features
        self.config = config
        self.source = source
        self.year = year

    # -- construction ------------------------------------------------------- #
    @classmethod
    def from_file(cls, path, config, class_field: Optional[str] = None):
        """Load reference points/polygons from any vector format geopandas reads."""
        import geopandas as gpd

        path = config.resolve(path)
        if not path.exists():
            raise ReferenceDataError(
                f"reference file not found: {path}\n"
                f"Create it with ReferenceData.write_template() and digitise in QGIS, "
                f"or set analysis.reference_source: worldcover."
            )

        gdf = gpd.read_file(path).to_crs(config.get("aoi.crs", "EPSG:4326"))
        field = class_field or config.get("analysis.reference_class_field", "class")
        if field not in gdf.columns:
            raise ReferenceDataError(
                f"reference file {path.name} has no {field!r} column. "
                f"Available columns: {list(gdf.columns)}"
            )
        cls.validate_labels(gdf[field].tolist(), config)

        features = gpd.GeoSeries(gdf.geometry).to_crs("EPSG:4326")
        ee = _ee()
        fc = ee.FeatureCollection(
            [
                ee.Feature(geom.__geo_interface__, {"class": int(label)})
                for geom, label in zip(features, gdf[field])
            ]
        )
        logger.info("loaded %d reference features from %s", len(gdf), path.name)
        return cls(fc, config, source=f"file:{path.name}")

    @classmethod
    def from_worldcover(cls, aoi, config, points_per_class: Optional[int] = None,
                        scale: int = 10, seed: int = 7):
        """Stratified samples from ESA WorldCover v200 (2021) remapped to project classes."""
        ee = _ee()
        class_map: Dict[int, int] = {
            int(k): int(v)
            for k, v in (config.get("analysis.worldcover.class_map") or {}).items()
        }
        if not class_map:
            raise ReferenceDataError("analysis.worldcover.class_map is empty")

        n = points_per_class or int(config.get("analysis.min_samples_per_class", 100))

        # Load collection, filter to AOI, mosaic and clip
        landcover = (
            ee.ImageCollection(WORLDCOVER_COLLECTION)
            .filterBounds(aoi)
            .mosaic()
            .select("Map")
            .clip(aoi)
        )

        # Remap WorldCover codes -> project class values (0 = unmapped/masked)
        remapped = landcover.remap(
            list(class_map.keys()), list(class_map.values()), 0
        ).rename("class")

        # Mask unmapped pixels (0)
        remapped_valid = remapped.updateMask(remapped.neq(0))

        # Stratified sampling guarantees n points per class present in the AOI
        samples = remapped_valid.stratifiedSample(
            numPoints=n,
            classBand="class",
            region=aoi,
            scale=scale,
            seed=seed,
            geometries=True,
        )

        return cls(samples, config, source="worldcover:v200", year=2021)

    @classmethod
    def build(cls, aoi, config):
        """Dispatch on ``analysis.reference_source``."""
        source = config.get("analysis.reference_source", "worldcover")
        if source == "file":
            return cls.from_file(
                config.get("analysis.reference_path", "data/reference/training_points.gpkg"), config
            )
        if source == "worldcover":
            return cls.from_worldcover(aoi, config)
        raise ReferenceDataError(
            f"unknown analysis.reference_source {source!r}; use 'file' or 'worldcover'"
        )

    # -- validation --------------------------------------------------------- #
    @staticmethod
    def validate_labels(labels: Sequence[int], config) -> None:
        valid = set(config.class_values)
        bad = sorted({int(x) for x in labels} - valid)
        if bad:
            raise ReferenceDataError(
                f"reference labels {bad} are not in the class scheme {sorted(valid)}"
            )
        if not labels:
            raise ReferenceDataError("reference data is empty")

    def class_counts(self) -> Dict[int, int]:
        """Observed sample counts per class (one server round-trip)."""
        ee = _ee()
        counts = self.features.aggregate_histogram("class").getInfo()
        return {int(k): int(v) for k, v in counts.items()}

    def check_balance(self) -> List[str]:
        """Return warnings about unbalanced or too-small classes."""
        ee = _ee()
        minimum = int(self.config.get("analysis.min_samples_per_class", 100))
        counts = self.class_counts()
        warnings: List[str] = []
        for value in self.config.class_values:
            n = counts.get(value, 0)
            if n == 0:
                warnings.append(f"class {value} ({self.config.lulc_classes[value].name}) has no samples")
            elif n < minimum:
                warnings.append(
                    f"class {value} ({self.config.lulc_classes[value].name}) has {n} samples, "
                    f"below the {minimum} minimum"
                )
        return warnings

    # -- splitting ---------------------------------------------------------- #
    def split(self, fraction: Optional[float] = None, seed: int = 11) -> Tuple["ReferenceData", "ReferenceData"]:
        """Stratified train/validation split."""
        ee = _ee()
        fraction = self.config.get("analysis.validation_split", 0.3) if fraction is None else float(fraction)
        if not 0 < fraction < 1:
            raise ValueError(f"validation split must be in (0, 1), got {fraction}")

        train_parts, val_parts = [], []
        counts = self.class_counts()
        for value in self.config.class_values:
            if counts.get(value, 0) == 0:
                continue
            subset = self.features.filter(ee.Filter.eq("class", value)).randomColumn("rand", seed)
            train_parts.append(subset.filter(ee.Filter.gt("rand", fraction)))
            val_parts.append(subset.filter(ee.Filter.lte("rand", fraction)))

        if not train_parts:
            raise ReferenceDataError("Training set is empty across all classes.")

        def merge(parts):
            out = parts[0]
            for part in parts[1:]:
                out = out.merge(part)
            return out

        return (
            ReferenceData(merge(train_parts), self.config, f"{self.source}|train"),
            ReferenceData(merge(val_parts), self.config, f"{self.source}|validation", self.year),
        )

    # -- authoring support -------------------------------------------------- #
    @staticmethod
    def write_template(path, config, rows: int = 30) -> Path:
        """Write an empty GeoPackage with the required schema for QGIS digitising."""
        import geopandas as gpd
        from shapely.geometry import Point

        bounds = config.get("aoi.expected_bounds", {}) or {}
        min_lon = float(bounds.get("min_lon", 38.7))
        max_lon = float(bounds.get("max_lon", 38.9))
        min_lat = float(bounds.get("min_lat", 8.9))
        max_lat = float(bounds.get("max_lat", 9.1))

        classes = config.class_values
        geometry, labels = [], []
        step_x = (max_lon - min_lon) / max(rows, 1)
        step_y = (max_lat - min_lat) / max(rows, 1)
        for i in range(rows):
            geometry.append(Point(min_lon + step_x * i, min_lat + step_y * i))
            labels.append(classes[i % len(classes)])

        gdf = gpd.GeoDataFrame(
            {
                "class": labels,
                "source": [""] * rows,
                "date": [""] * rows,
                "notes": [""] * rows,
            },
            geometry=geometry,
            crs="EPSG:4326",
        )
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        gdf.to_file(path, driver="GPKG", layer="reference_points")
        logger.info("reference template written: %s", path)
        return path


# --------------------------------------------------------------------------- #
# Classifier
# --------------------------------------------------------------------------- #
class LULCClassifier:
    """Random Forest LULC classification with honest accuracy assessment."""

    def __init__(self, aoi, config):
        self.aoi = aoi
        self.config = config

    def classify(
        self,
        feature_stack,
        year: int,
        reference: Optional[ReferenceData] = None,
        sensor: str = "landsat",
        scale: Optional[int] = None,
    ) -> Tuple[object, Dict[str, object]]:
        """Classify a feature stack with Random Forest and validate training samples."""
        ee = _ee()
        if reference is None:
            reference = ReferenceData.build(self.aoi, self.config)

        warnings = reference.check_balance()
        for warning in warnings:
            logger.warning("reference data: %s", warning)

        if reference.year is not None:
            offset = abs(reference.year - year)
            if offset >= 3:
                logger.warning(
                    "reference data is from %d but the classification target is %d "
                    "(%d year offset). Land cover change over that interval means the "
                    "training labels describe a different surface than the image. "
                    "Collect epoch-specific reference data for historical epochs.",
                    reference.year, year, offset,
                )

        bands = feature_stack.bandNames().getInfo()
        scale = scale or int(self.config.get("processing.scale", 30))
        train, validation = reference.split()

        # tileScale=4 prevents memory limits when sampling wide feature stacks
        training_sample = feature_stack.sampleRegions(
            collection=train.features,
            properties=["class"],
            scale=scale,
            tileScale=4,
            geometries=False,
        )
        validation_sample = feature_stack.sampleRegions(
            collection=validation.features,
            properties=["class"],
            scale=scale,
            tileScale=4,
            geometries=False,
        )

        # Pre-flight sanity check: fail early with an actionable message
        n_train = training_sample.size().getInfo()
        if n_train == 0:
            raise ReferenceDataError(
                f"No valid cloud-free pixels could be sampled for year {year}. "
                "The image stack is entirely masked (usually due to cloud cover). "
                "Try increasing the cloud threshold slider (e.g. to 40%), "
                "switching the compositing season to 'dry', or picking a different year."
            )

        n_trees = int(self.config.get("analysis.rf_trees", 200))
        classifier = ee.Classifier.smileRandomForest(n_trees).train(
            features=training_sample, classProperty="class", inputProperties=bands
        )

        classified = feature_stack.classify(classifier).rename("lulc").toInt()
        classified = classified.set(
            {
                "year": year,
                "sensor": sensor,
                "classifier": "smileRandomForest",
                "n_trees": n_trees,
                "n_features": len(bands),
                "n_classes": len(self.config.class_values),
                "reference_source": reference.source,
                "reference_year": reference.year or "unknown",
                "scale": scale,
            }
        )

        info = {
            "bands": bands,
            "n_trees": n_trees,
            "scale": scale,
            "reference_source": reference.source,
            "reference_warnings": warnings,
            "training_features": training_sample,
            "validation_features": validation_sample,
            "n_training_samples": n_train,
        }
        return classified, info

    def accuracy(self, classified, validation: ReferenceData, scale: Optional[int] = None) -> Dict[str, object]:
        """Confusion matrix and per-class accuracy on held-out reference data."""
        ee = _ee()
        scale = scale or int(self.config.get("processing.scale", 30))
        sample = classified.sampleRegions(
            collection=validation.features,
            properties=["class"],
            scale=scale,
            tileScale=4,
            geometries=False,
        )
        n = sample.size().getInfo()
        if not n:
            raise ReferenceDataError("no validation samples fell inside the AOI")

        matrix = sample.errorMatrix("class", "lulc")
        raw = np.array(matrix.getInfo(), dtype=float)
        order = [int(x) for x in matrix.order().getInfo()]

        oa = float(matrix.accuracy().getInfo())
        kappa = float(matrix.kappa().getInfo())

        row_sums = raw.sum(axis=1)
        col_sums = raw.sum(axis=0)
        diag = np.diag(raw)

        prod_acc, cons_acc, n_ref, n_pred = {}, {}, {}, {}
        for idx, cls_id in enumerate(order):
            prod_acc[cls_id] = float(diag[idx] / row_sums[idx]) if row_sums[idx] > 0 else 0.0
            cons_acc[cls_id] = float(diag[idx] / col_sums[idx]) if col_sums[idx] > 0 else 0.0
            n_ref[cls_id] = int(row_sums[idx])
            n_pred[cls_id] = int(col_sums[idx])

        values = self.config.class_values
        names = self.config.class_names

        rows = []
        for val, name in zip(values, names):
            p = prod_acc.get(val, np.nan)
            c = cons_acc.get(val, np.nan)
            rows.append(
                {
                    "class": val,
                    "name": name,
                    "producers_accuracy": p,
                    "consumers_accuracy": c,
                    "omission": 1.0 - p if not np.isnan(p) else np.nan,
                    "commission": 1.0 - c if not np.isnan(c) else np.nan,
                    "n_reference": n_ref.get(val, 0),
                    "n_classified": n_pred.get(val, 0),
                }
            )

        per_class = pd.DataFrame(rows)

        result = {
            "overall_accuracy": oa,
            "kappa": kappa,
            "n_samples": n,
            "confusion_matrix": raw.astype(int),
            "matrix_order": order,
            "per_class": per_class,
            "reference_source": validation.source,
        }

        logger.info(
            "accuracy: OA=%.4f kappa=%.4f on %d samples (%s)",
            result["overall_accuracy"], result["kappa"], n, validation.source,
        )
        return result

    def format_accuracy(self, result: Dict[str, object]) -> str:
        lines = [
            "=" * 78,
            "ACCURACY ASSESSMENT",
            "=" * 78,
            f"reference source  : {result['reference_source']}",
            f"samples           : {result['n_samples']}",
            f"overall accuracy  : {result['overall_accuracy']:.4f}",
            f"kappa             : {result['kappa']:.4f}",
            "-" * 78,
            result["per_class"].to_string(index=False, float_format=lambda v: f"{v:.4f}" if pd.notnull(v) else "N/A"),
            "=" * 78,
        ]
        return "\n".join(lines)

    def class_areas(self, classified, year: int) -> Dict[str, object]:
        ee = _ee()
        scale = int(self.config.get("processing.scale", 30))
        counts = (
            classified.reduceRegion(
                reducer=ee.Reducer.frequencyHistogram(),
                geometry=self.aoi,
                scale=scale,
                maxPixels=int(self.config.get("processing.max_pixels", 1e9)),
                tileScale=4,
            )
            .get("lulc")
            .getInfo()
        )
        counts = {int(k): int(v) for k, v in (counts or {}).items()}
        pixel_km2 = (scale * scale) / 1_000_000.0

        rows = []
        for value, cls in self.config.lulc_classes.items():
            pixels = counts.get(value, 0)
            rows.append({"class": value, "name": cls.name, "pixels": pixels, "area_km2": pixels * pixel_km2})
        table = pd.DataFrame(rows)
        total = float(table["area_km2"].sum())
        table["percent"] = np.where(total > 0, table["area_km2"] / total * 100.0, 0.0)

        return {
            "year": year,
            "table": table,
            "total_area_km2": total,
            "areas_km2": dict(zip(table["name"], table["area_km2"])),
            "percentages": dict(zip(table["name"], table["percent"])),
            "scale": scale,
            "pixel_counts": counts,
        }

    def format_areas(self, result: Dict[str, object]) -> str:
        table = result["table"]
        lines = [
            "=" * 78,
            f"LULC CLASS AREAS - {result['year']}",
            "=" * 78,
            table.to_string(index=False, float_format=lambda v: f"{v:,.2f}"),
            "-" * 78,
            f"{'TOTAL':<30}{result['total_area_km2']:>12,.2f} km2",
            "=" * 78,
        ]
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Change detection
# --------------------------------------------------------------------------- #
class LULCChangeDetector:
    """Post-classification change detection."""

    CODE_BASE = 100

    def __init__(self, aoi, config):
        self.aoi = aoi
        self.config = config

    @classmethod
    def transition_code(cls, from_class: int, to_class: int) -> int:
        return from_class * cls.CODE_BASE + to_class

    @classmethod
    def decode_transition(cls, code: int) -> Tuple[int, int]:
        return divmod(int(code), cls.CODE_BASE)

    def transition_matrix(self, lulc_t1, lulc_t2, year_t1: int, year_t2: int,
                          scale: Optional[int] = None) -> Dict[str, object]:
        """Full transition matrix in ONE server round-trip."""
        ee = _ee()
        scale = scale or int(self.config.get("processing.scale", 30))
        pixel_km2 = (scale * scale) / 1_000_000.0
        values = self.config.class_values

        combined = lulc_t1.multiply(self.CODE_BASE).add(lulc_t2).rename("transition").toInt()
        histogram = (
            combined.reduceRegion(
                reducer=ee.Reducer.frequencyHistogram(),
                geometry=self.aoi,
                scale=scale,
                maxPixels=int(self.config.get("processing.max_pixels", 1e9)),
                tileScale=4,
            )
            .get("transition")
            .getInfo()
        )
        histogram = {int(k): int(v) for k, v in (histogram or {}).items()}

        matrix = np.zeros((len(values), len(values)), dtype=float)
        unknown = {}
        for code, pixels in histogram.items():
            from_class, to_class = self.decode_transition(code)
            if from_class in values and to_class in values:
                i, j = values.index(from_class), values.index(to_class)
                matrix[i, j] = pixels * pixel_km2
            else:
                unknown[code] = pixels * pixel_km2

        names = self.config.class_names
        table = pd.DataFrame(
            matrix,
            index=pd.Index([f"{n} ({year_t1})" for n in names], name="from"),
            columns=pd.Index([f"{n} ({year_t2})" for n in names], name="to"),
        )
        stats = self.change_statistics(matrix)
        return {
            "matrix": matrix,
            "table": table,
            "change_stats": stats,
            "year_t1": year_t1,
            "year_t2": year_t2,
            "scale": scale,
            "total_area_km2": float(matrix.sum()),
            "unaccounted_km2": sum(unknown.values()),
        }

    def change_statistics(self, matrix: np.ndarray, class_values=None, class_names=None) -> pd.DataFrame:
        """Gain, loss, net change and persistence per class."""
        n = matrix.shape[0]
        values = list(class_values) if class_values is not None else self.config.class_values
        names = list(class_names) if class_names is not None else self.config.class_names
        persistence = np.diag(matrix)
        gross_gain = matrix.sum(axis=0) - persistence
        gross_loss = matrix.sum(axis=1) - persistence
        net = gross_gain - gross_loss
        total_t1 = matrix.sum(axis=1)
        return pd.DataFrame(
            {
                "class": values,
                "name": names,
                "area_t1_km2": total_t1,
                "persistence_km2": persistence,
                "gross_gain_km2": gross_gain,
                "gross_loss_km2": gross_loss,
                "net_change_km2": net,
                "percent_change": np.where(
                    total_t1 > 0, net / np.where(total_t1 > 0, total_t1, 1) * 100.0, np.nan
                ),
            }
        )

    def annual_rates(self, stats: pd.DataFrame, year_t1: int, year_t2: int) -> pd.DataFrame:
        """Compound annual growth rate (CAGR) per class."""
        n = max(year_t2 - year_t1, 1)
        matrix_gain = stats["area_t1_km2"] + stats["net_change_km2"]
        ratio = np.where(stats["area_t1_km2"] > 0, matrix_gain / stats["area_t1_km2"], np.nan)
        out = stats.copy()
        out["interval_years"] = n
        out["cagr_percent"] = (np.power(ratio, 1.0 / n) - 1.0) * 100.0
        return out

    def urban_expansion(self, lulc_t1, lulc_t2, year_t1: int, year_t2: int,
                        scale: Optional[int] = None) -> Tuple[object, Dict[str, object]]:
        """Persistent / new / lost built-up, plus standard expansion metrics."""
        ee = _ee()
        scale = scale or int(self.config.get("processing.scale", 30))
        urban = int(self.config.urban_class_value)

        persistent = lulc_t1.eq(urban).And(lulc_t2.eq(urban))
        new = lulc_t1.neq(urban).And(lulc_t2.eq(urban))
        lost = lulc_t1.eq(urban).And(lulc_t2.neq(urban))

        expansion = (
            ee.Image.constant(0).toInt()
            .where(persistent, 1)
            .where(new, 2)
            .where(lost, 3)
            .rename("urban_expansion")
        )

        counts = (
            expansion.reduceRegion(
                reducer=ee.Reducer.frequencyHistogram(),
                geometry=self.aoi,
                scale=scale,
                maxPixels=int(self.config.get("processing.max_pixels", 1e9)),
                tileScale=4,
            )
            .get("urban_expansion")
            .getInfo()
        )
        counts = {int(k): int(v) for k, v in (counts or {}).items()}
        pixel_km2 = (scale * scale) / 1_000_000.0
        km2 = {code: counts.get(code, 0) * pixel_km2 for code in (0, 1, 2, 3)}

        total_t1 = km2[1] + km2[3]
        total_t2 = km2[1] + km2[2]
        net = total_t2 - total_t1
        n_years = max(year_t2 - year_t1, 1)
        cagr = ((total_t2 / total_t1) ** (1.0 / n_years) - 1.0) * 100.0 if total_t1 > 0 else float("nan")

        stats = {
            "year_t1": year_t1,
            "year_t2": year_t2,
            "persistent_km2": km2[1],
            "new_km2": km2[2],
            "loss_km2": km2[3],
            "unchanged_km2": km2[0],
            "total_t1_km2": total_t1,
            "total_t2_km2": total_t2,
            "net_change_km2": net,
            "expansion_rate_percent": (net / total_t1 * 100.0) if total_t1 > 0 else float("nan"),
            "cagr_percent": cagr,
            "scale": scale,
        }
        return expansion, stats

    def format_transitions(self, result: Dict[str, object]) -> str:
        lines = [
            "=" * 78,
            f"LULC CHANGE: {result['year_t1']} -> {result['year_t2']}",
            "=" * 78,
            "Transition matrix (km2), rows = earlier year:",
            result["table"].to_string(float_format=lambda v: f"{v:,.2f}"),
            "",
            result["change_stats"].to_string(index=False, float_format=lambda v: f"{v:,.2f}"),
            "-" * 78,
            f"total classified area : {result['total_area_km2']:,.2f} km2",
            f"unaccounted (no-data) : {result['unaccounted_km2']:,.2f} km2",
            "=" * 78,
        ]
        return "\n".join(lines)