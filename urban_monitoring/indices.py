"""
urban_monitoring.indices
=========================

Spectral index computation engine for Landsat and Sentinel-2 imagery.
All band names strictly follow Earth Engine naming rules (no leading underscores).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple, Union

import ee

LOG = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Sensor enum
# ---------------------------------------------------------------------------

class Sensor(Enum):
    """Supported sensor families."""
    L5 = "L5"
    L8 = "L8"
    L9 = "L9"
    S2 = "S2"

    @property
    def is_landsat(self) -> bool:
        return self in (Sensor.L5, Sensor.L8, Sensor.L9)

    @property
    def is_sentinel(self) -> bool:
        return self == Sensor.S2

    @property
    def has_thermal(self) -> bool:
        return self.is_landsat

    @property
    def has_red_edge(self) -> bool:
        return self.is_sentinel

    @classmethod
    def all_landsat(cls) -> FrozenSet["Sensor"]:
        return frozenset({cls.L5, cls.L8, cls.L9})

    @classmethod
    def all_sensors(cls) -> FrozenSet["Sensor"]:
        return frozenset({cls.L5, cls.L8, cls.L9, cls.S2})


class IndexCategory(Enum):
    VEGETATION = "vegetation"
    WATER = "water"
    URBAN = "urban"
    SOIL = "soil"
    THERMAL = "thermal"
    MOISTURE = "moisture"
    GEOLOGY = "geology"
    COMPOSITE = "composite"
    BURN = "burn"


# ---------------------------------------------------------------------------
# Index errors
# ---------------------------------------------------------------------------

class IndexError(Exception):
    """Base index error."""

class IndexConfigError(IndexError):
    """Wrong sensor, missing band, etc."""

class IndexQCError(IndexError):
    """Quality control failure."""


# ---------------------------------------------------------------------------
# Band name maps — native → harmonised
# ---------------------------------------------------------------------------

BAND_MAPS: Dict[Sensor, Dict[str, str]] = {
    Sensor.L5: {
        "SR_B1": "blue", "SR_B2": "green", "SR_B3": "red",
        "SR_B4": "nir", "SR_B5": "swir1", "SR_B7": "swir2",
        "ST_B6": "thermal",
    },
    Sensor.L8: {
        "SR_B2": "blue", "SR_B3": "green", "SR_B4": "red",
        "SR_B5": "nir", "SR_B6": "swir1", "SR_B7": "swir2",
        "ST_B10": "thermal",
    },
    Sensor.L9: {
        "SR_B2": "blue", "SR_B3": "green", "SR_B4": "red",
        "SR_B5": "nir", "SR_B6": "swir1", "SR_B7": "swir2",
        "ST_B10": "thermal",
    },
    Sensor.S2: {
        "B2": "blue", "B3": "green", "B4": "red",
        "B5": "rededge1", "B6": "rededge2", "B7": "rededge3",
        "B8": "nir", "B8A": "rededge4",
        "B11": "swir1", "B12": "swir2",
    },
}


# ---------------------------------------------------------------------------
# SpectralIndex dataclass
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SpectralIndex:
    name: str
    full_name: str
    category: IndexCategory
    formula: str
    bands: Tuple[str, ...]
    valid_range: Tuple[float, float]
    sensors: FrozenSet[Sensor]
    compute: Callable[[ee.Image], ee.Image]
    description: str = ""
    reference: str = ""

    def supports(self, sensor: Sensor) -> bool:
        return sensor in self.sensors


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_LANDSAT = Sensor.all_landsat()
_SENTINEL = frozenset({Sensor.S2})
_ALL = Sensor.all_sensors()


def _nd(img: ee.Image, b1: str, b2: str, name: str) -> ee.Image:
    """Normalised difference with valid Earth Engine band name."""
    return img.normalizedDifference([b1, b2]).rename(name)


def _expr(img: ee.Image, expression: str, band_map: Dict[str, str], name: str) -> ee.Image:
    """Expression with band selection."""
    mapping = {k: img.select(v) for k, v in band_map.items()}
    return img.expression(expression, mapping).rename(name)


# ---------------------------------------------------------------------------
# Compound index helpers
# ---------------------------------------------------------------------------

def _compute_ibi(img: ee.Image) -> ee.Image:
    ndbi = _nd(img, "swir1", "nir", "ndbiPart")
    savi = img.expression(
        "1.5 * (NIR - RED) / (NIR + RED + 0.5)",
        {"NIR": img.select("nir"), "RED": img.select("red")}
    )
    mndwi = _nd(img, "green", "swir1", "mndwiPart")
    combined = savi.add(mndwi).divide(2.0)
    denom = ndbi.add(combined)
    denom = denom.where(denom.eq(0), 1.0)
    return ndbi.subtract(combined).divide(denom).rename("IBI")


def _compute_emissivity(img: ee.Image) -> ee.Image:
    ndvi = _nd(img, "nir", "red", "ndviPart")
    fvc = ndvi.subtract(0.05).divide(0.80).clamp(0, 1)
    e_soil, e_veg, cavity = 0.973, 0.985, 0.005
    emiss = (
        fvc.multiply(e_veg)
        .add(fvc.multiply(-1).add(1).multiply(e_soil))
        .add(fvc.multiply(fvc.multiply(-1).add(1)).multiply(cavity))
    )
    emiss = emiss.where(ndvi.lt(0.2), e_soil)
    emiss = emiss.where(ndvi.gt(0.7), e_veg)
    return emiss.rename("EMISSIVITY")


def _tasseled_cap(img: ee.Image, component: str) -> ee.Image:
    coeffs = {
        "brightness": [0.3029, 0.2786, 0.4733, 0.5599, 0.5080, 0.1872],
        "greenness":  [-0.2941, -0.2430, -0.5424, 0.7276, 0.0713, -0.1608],
        "wetness":    [0.1511, 0.1973, 0.3283, 0.3407, -0.7117, -0.4559],
    }
    c = coeffs[component]
    bands = ["blue", "green", "red", "nir", "swir1", "swir2"]
    arr = img.select(bands).toArray()
    coeff_img = ee.Image(ee.Array(c))
    result = arr.multiply(coeff_img).arrayReduce(ee.Reducer.sum(), [0]).arrayGet(0)
    return result.rename(f"TC_{component.upper()}")


# ---------------------------------------------------------------------------
# Index Registry
# ---------------------------------------------------------------------------

class IndexRegistry:
    """Catalogue of all spectral indices."""

    def __init__(self) -> None:
        self._indices: Dict[str, SpectralIndex] = {}
        self._populate()

    def register(self, idx: SpectralIndex) -> None:
        self._indices[idx.name] = idx

    def get(self, name: str) -> SpectralIndex:
        key = name.upper().replace("-", "_")
        if key not in self._indices:
            available = ", ".join(sorted(self._indices))
            raise KeyError(f"Unknown index '{name}'. Available: {available}")
        return self._indices[key]

    def list_all(self) -> List[SpectralIndex]:
        return sorted(self._indices.values(), key=lambda i: i.name)

    def list_for_sensor(self, sensor: Sensor) -> List[SpectralIndex]:
        return [i for i in self.list_all() if i.supports(sensor)]

    def list_by_category(self, cat: IndexCategory) -> List[SpectralIndex]:
        return [i for i in self.list_all() if i.category == cat]

    def names(self) -> List[str]:
        return sorted(self._indices.keys())

    def categories(self) -> Dict[str, List[str]]:
        out: Dict[str, List[str]] = {}
        for i in self.list_all():
            out.setdefault(i.category.value, []).append(i.name)
        return out

    def summary_table(self) -> List[Dict[str, str]]:
        rows = []
        for i in self.list_all():
            rows.append({
                "name": i.name,
                "full_name": i.full_name,
                "category": i.category.value,
                "formula": i.formula,
                "bands": ", ".join(i.bands),
                "range": f"[{i.valid_range[0]}, {i.valid_range[1]}]",
                "sensors": ", ".join(sorted(s.value for s in i.sensors)),
                "reference": i.reference,
            })
        return rows

    def __contains__(self, name: str) -> bool:
        return name.upper().replace("-", "_") in self._indices

    def __len__(self) -> int:
        return len(self._indices)

    # -----------------------------------------------------------------------
    # Built-in index formulas
    # -----------------------------------------------------------------------
    def _populate(self) -> None:
        R = self.register

        # =================== VEGETATION ====================================

        R(SpectralIndex("NDVI", "Normalized Difference Vegetation Index",
            IndexCategory.VEGETATION, "(NIR-Red)/(NIR+Red)",
            ("nir", "red"), (-1, 1), _ALL,
            lambda img: _nd(img, "nir", "red", "NDVI"),
            "Most widely used vegetation index.", "Rouse et al., 1974"))

        R(SpectralIndex("EVI", "Enhanced Vegetation Index",
            IndexCategory.VEGETATION, "2.5*(NIR-Red)/(NIR+6*Red-7.5*Blue+1)",
            ("nir", "red", "blue"), (-1, 1), _ALL,
            lambda img: _expr(img,
                "2.5*(NIR-RED)/(NIR+6.0*RED-7.5*BLUE+1.0)",
                {"NIR": "nir", "RED": "red", "BLUE": "blue"}, "EVI"),
            "Atmospheric and soil corrected.", "Huete et al., 2002"))

        R(SpectralIndex("EVI2", "Enhanced Vegetation Index 2",
            IndexCategory.VEGETATION, "2.5*(NIR-Red)/(NIR+2.4*Red+1)",
            ("nir", "red"), (-1, 1), _ALL,
            lambda img: _expr(img,
                "2.5*(NIR-RED)/(NIR+2.4*RED+1.0)",
                {"NIR": "nir", "RED": "red"}, "EVI2"),
            "Two-band EVI without blue.", "Jiang et al., 2008"))

        R(SpectralIndex("SAVI", "Soil Adjusted Vegetation Index",
            IndexCategory.VEGETATION, "1.5*(NIR-Red)/(NIR+Red+0.5)",
            ("nir", "red"), (-1.5, 1.5), _ALL,
            lambda img: _expr(img,
                "1.5*(NIR-RED)/(NIR+RED+0.5)",
                {"NIR": "nir", "RED": "red"}, "SAVI"),
            "Soil brightness correction L=0.5.", "Huete, 1988"))

        R(SpectralIndex("MSAVI", "Modified Soil Adjusted Vegetation Index",
            IndexCategory.VEGETATION,
            "(2*NIR+1-sqrt((2*NIR+1)^2-8*(NIR-Red)))/2",
            ("nir", "red"), (-1, 1), _ALL,
            lambda img: _expr(img,
                "(2.0*NIR+1.0-sqrt(pow(2.0*NIR+1.0,2)-8.0*(NIR-RED)))/2.0",
                {"NIR": "nir", "RED": "red"}, "MSAVI"),
            "Self-adjusting L factor.", "Qi et al., 1994"))

        R(SpectralIndex("GNDVI", "Green NDVI",
            IndexCategory.VEGETATION, "(NIR-Green)/(NIR+Green)",
            ("nir", "green"), (-1, 1), _ALL,
            lambda img: _nd(img, "nir", "green", "GNDVI"),
            "Chlorophyll-sensitive.", "Gitelson et al., 1996"))

        R(SpectralIndex("NDRE", "Normalized Difference Red-Edge",
            IndexCategory.VEGETATION, "(NIR-rededge1)/(NIR+rededge1)",
            ("nir", "rededge1"), (-1, 1), _SENTINEL,
            lambda img: _nd(img, "nir", "rededge1", "NDRE"),
            "Sentinel-2 only. Canopy chlorophyll.", "Gitelson & Merzlyak, 1994"))

        R(SpectralIndex("IRECI", "Inverted Red-Edge Chlorophyll Index",
            IndexCategory.VEGETATION,
            "(rededge3-Red)/(rededge1/rededge2)",
            ("red", "rededge1", "rededge2", "rededge3"), (-10, 10), _SENTINEL,
            lambda img: _expr(img,
                "(RE3-RED)/(RE1/RE2)",
                {"RED": "red", "RE1": "rededge1", "RE2": "rededge2",
                 "RE3": "rededge3"}, "IRECI"),
            "Sentinel-2 chlorophyll/LAI.", "Frampton et al., 2013"))

        R(SpectralIndex("CIRE", "Chlorophyll Index Red-Edge",
            IndexCategory.VEGETATION, "(NIR/rededge1)-1",
            ("nir", "rededge1"), (-1, 20), _SENTINEL,
            lambda img: img.select("nir").divide(
                img.select("rededge1")).subtract(1).rename("CIRE"),
            "Sentinel-2 chlorophyll.", "Gitelson et al., 2003"))

        R(SpectralIndex("CGREEN", "Chlorophyll Index Green",
            IndexCategory.VEGETATION, "(NIR/Green)-1",
            ("nir", "green"), (-1, 20), _ALL,
            lambda img: img.select("nir").divide(
                img.select("green")).subtract(1).rename("CGREEN"),
            "Chlorophyll via green band.", "Gitelson et al., 2003"))

        R(SpectralIndex("FVC", "Fractional Vegetation Cover",
            IndexCategory.VEGETATION,
            "(NDVI-NDVIs)/(NDVIv-NDVIs)",
            ("nir", "red"), (0, 1), _ALL,
            lambda img: _nd(img, "nir", "red", "ndviPart").subtract(0.05).divide(
                0.80).clamp(0, 1).rename("FVC"),
            "Fraction of pixel covered by vegetation.", "Carlson & Ripley, 1997"))

        R(SpectralIndex("LAI", "Leaf Area Index (from EVI)",
            IndexCategory.VEGETATION, "3.618*EVI-0.118",
            ("nir", "red", "blue"), (0, 8), _ALL,
            lambda img: _expr(img,
                "2.5*(NIR-RED)/(NIR+6.0*RED-7.5*BLUE+1.0)",
                {"NIR": "nir", "RED": "red", "BLUE": "blue"},
                "LAI").multiply(3.618).subtract(0.118).max(0).rename("LAI"),
            "Empirical LAI from EVI.", "Boegh et al., 2002"))

        # =================== WATER =========================================

        R(SpectralIndex("NDWI", "Normalized Difference Water Index",
            IndexCategory.WATER, "(Green-NIR)/(Green+NIR)",
            ("green", "nir"), (-1, 1), _ALL,
            lambda img: _nd(img, "green", "nir", "NDWI"),
            "Open water delineation.", "McFeeters, 1996"))

        R(SpectralIndex("MNDWI", "Modified NDWI",
            IndexCategory.WATER, "(Green-SWIR1)/(Green+SWIR1)",
            ("green", "swir1"), (-1, 1), _ALL,
            lambda img: _nd(img, "green", "swir1", "MNDWI"),
            "Reduces built-up noise.", "Xu, 2006"))

        R(SpectralIndex("AWEI_NSH", "Automated Water Extraction (no shadow)",
            IndexCategory.WATER,
            "4*(Green-SWIR1)-(0.25*NIR+2.75*SWIR2)",
            ("green", "nir", "swir1", "swir2"), (-6, 6), _ALL,
            lambda img: _expr(img,
                "4.0*(GREEN-SWIR1)-(0.25*NIR+2.75*SWIR2)",
                {"GREEN": "green", "NIR": "nir", "SWIR1": "swir1",
                 "SWIR2": "swir2"}, "AWEI_NSH"),
            "Shadow-free water extraction.", "Feyisa et al., 2014"))

        R(SpectralIndex("AWEI_SH", "Automated Water Extraction (shadow)",
            IndexCategory.WATER,
            "Blue+2.5*Green-1.5*(NIR+SWIR1)-0.25*SWIR2",
            ("blue", "green", "nir", "swir1", "swir2"), (-6, 6), _ALL,
            lambda img: _expr(img,
                "BLUE+2.5*GREEN-1.5*(NIR+SWIR1)-0.25*SWIR2",
                {"BLUE": "blue", "GREEN": "green", "NIR": "nir",
                 "SWIR1": "swir1", "SWIR2": "swir2"}, "AWEI_SH"),
            "Shadow-corrected water.", "Feyisa et al., 2014"))

        R(SpectralIndex("WRI", "Water Ratio Index",
            IndexCategory.WATER, "(Green+Red)/(NIR+SWIR1)",
            ("green", "red", "nir", "swir1"), (0, 10), _ALL,
            lambda img: _expr(img,
                "(GREEN+RED)/(NIR+SWIR1)",
                {"GREEN": "green", "RED": "red", "NIR": "nir",
                 "SWIR1": "swir1"}, "WRI"),
            "Values > 1 indicate water.", "Shen & Li, 2010"))

        # =================== URBAN / BUILT-UP ==============================

        R(SpectralIndex("NDBI", "Normalized Difference Built-up Index",
            IndexCategory.URBAN, "(SWIR1-NIR)/(SWIR1+NIR)",
            ("swir1", "nir"), (-1, 1), _ALL,
            lambda img: _nd(img, "swir1", "nir", "NDBI"),
            "Built-up area delineation.", "Zha et al., 2003"))

        R(SpectralIndex("UI", "Urban Index",
            IndexCategory.URBAN, "(SWIR2-NIR)/(SWIR2+NIR)",
            ("swir2", "nir"), (-1, 1), _ALL,
            lambda img: _nd(img, "swir2", "nir", "UI"),
            "SWIR2-based urban discrimination.", "Kawamura et al., 1996"))

        R(SpectralIndex("BUI", "Built-Up Index (NDBI-NDVI)",
            IndexCategory.URBAN, "NDBI-NDVI",
            ("swir1", "nir", "red"), (-2, 2), _ALL,
            lambda img: _nd(img, "swir1", "nir", "ndbiPart").subtract(
                _nd(img, "nir", "red", "ndviPart")
            ).rename("BUI"),
            "Reduces vegetation confusion.", "He et al., 2010"))

        R(SpectralIndex("IBI", "Index-based Built-up Index",
            IndexCategory.URBAN,
            "(NDBI-(SAVI+MNDWI)/2)/(NDBI+(SAVI+MNDWI)/2)",
            ("nir", "red", "green", "swir1"), (-1, 1), _ALL,
            lambda img: _compute_ibi(img),
            "Combines NDBI, SAVI, MNDWI.", "Xu, 2008"))

        R(SpectralIndex("EBBI", "Enhanced Built-up and Bareness Index",
            IndexCategory.URBAN,
            "(SWIR1-NIR)/(10*sqrt(SWIR1+thermal))",
            ("swir1", "nir", "thermal"), (-1, 1), _LANDSAT,
            lambda img: _expr(img,
                "(SWIR1-NIR)/(10.0*sqrt(SWIR1+THERMAL))",
                {"SWIR1": "swir1", "NIR": "nir", "THERMAL": "thermal"},
                "EBBI"),
            "Landsat only. Thermal-enhanced.", "As-syakur et al., 2012"))

        R(SpectralIndex("NDBAI", "Normalized Difference Bareness Index",
            IndexCategory.URBAN, "(SWIR1-thermal)/(SWIR1+thermal)",
            ("swir1", "thermal"), (-1, 1), _LANDSAT,
            lambda img: _nd(img, "swir1", "thermal", "NDBAI"),
            "Landsat thermal. Bare vs built.", "Zhao & Chen, 2005"))

        R(SpectralIndex("ISA", "Impervious Surface Area",
            IndexCategory.URBAN, "1-FVC",
            ("nir", "red"), (0, 1), _ALL,
            lambda img: _nd(img, "nir", "red", "ndviPart").subtract(
                0.05).divide(0.80).clamp(0, 1).multiply(-1).add(1).rename("ISA"),
            "Spectral ISA proxy.", "Carlson & Arthur, 2000"))

        R(SpectralIndex("VIBI", "Vegetation minus Built-up Index",
            IndexCategory.URBAN, "NDVI-NDBI",
            ("nir", "red", "swir1"), (-2, 2), _ALL,
            lambda img: _nd(img, "nir", "red", "ndviPart").subtract(
                _nd(img, "swir1", "nir", "ndbiPart")
            ).rename("VIBI"),
            "Positive = vegetation dominant.", "Estoque & Murayama, 2015"))

        # =================== SOIL ==========================================

        R(SpectralIndex("BSI", "Bare Soil Index",
            IndexCategory.SOIL,
            "((SWIR1+Red)-(NIR+Blue))/((SWIR1+Red)+(NIR+Blue))",
            ("blue", "red", "nir", "swir1"), (-1, 1), _ALL,
            lambda img: _expr(img,
                "((SWIR1+RED)-(NIR+BLUE)) / ((SWIR1+RED)+(NIR+BLUE))",
                {"BLUE": "blue", "RED": "red", "NIR": "nir",
                 "SWIR1": "swir1"}, "BSI"),
            "Bare soil enhancement.", "Rikimaru et al., 2002"))

        R(SpectralIndex("DBSI", "Dry Bare Soil Index",
            IndexCategory.SOIL, "(SWIR1-Green)/(SWIR1+Green)-NDVI",
            ("green", "nir", "red", "swir1"), (-2, 2), _ALL,
            lambda img: _nd(img, "swir1", "green", "dbsPart").subtract(
                _nd(img, "nir", "red", "ndviPart")
            ).rename("DBSI"),
            "Semi-arid bare soil.", "Rasul et al., 2018"))

        # =================== MOISTURE ======================================

        R(SpectralIndex("NDMI", "Normalized Difference Moisture Index",
            IndexCategory.MOISTURE, "(NIR-SWIR1)/(NIR+SWIR1)",
            ("nir", "swir1"), (-1, 1), _ALL,
            lambda img: _nd(img, "nir", "swir1", "NDMI"),
            "Vegetation water content.", "Gao, 1996"))

        R(SpectralIndex("NMDI", "Normalized Multi-band Drought Index",
            IndexCategory.MOISTURE,
            "(NIR-(SWIR1-SWIR2))/(NIR+(SWIR1-SWIR2))",
            ("nir", "swir1", "swir2"), (-1, 1), _ALL,
            lambda img: _expr(img,
                "(NIR-(SWIR1-SWIR2))/(NIR+(SWIR1-SWIR2))",
                {"NIR": "nir", "SWIR1": "swir1", "SWIR2": "swir2"}, "NMDI"),
            "Soil and vegetation moisture.", "Wang & Qu, 2007"))

        R(SpectralIndex("MSI", "Moisture Stress Index",
            IndexCategory.MOISTURE, "SWIR1/NIR",
            ("swir1", "nir"), (0, 4), _ALL,
            lambda img: img.select("swir1").divide(
                img.select("nir")).rename("MSI"),
            "Higher = more stress.", "Rock et al., 1986"))

        # =================== GEOLOGY =======================================

        R(SpectralIndex("CMR", "Clay Minerals Ratio",
            IndexCategory.GEOLOGY, "SWIR1/SWIR2",
            ("swir1", "swir2"), (0, 5), _ALL,
            lambda img: img.select("swir1").divide(
                img.select("swir2")).rename("CMR"),
            "Clay mineral discriminator.", "Drury, 1993"))

        R(SpectralIndex("FMR", "Ferrous Minerals Ratio",
            IndexCategory.GEOLOGY, "SWIR1/NIR",
            ("swir1", "nir"), (0, 5), _ALL,
            lambda img: img.select("swir1").divide(
                img.select("nir")).rename("FMR"),
            "Iron-bearing minerals.", "Segal, 1982"))

        R(SpectralIndex("IOR", "Iron Oxide Ratio",
            IndexCategory.GEOLOGY, "Red/Blue",
            ("red", "blue"), (0, 10), _ALL,
            lambda img: img.select("red").divide(
                img.select("blue")).rename("IOR"),
            "Iron oxide/laterite.", "Segal, 1982"))

        # =================== BURN ==========================================

        R(SpectralIndex("NBR", "Normalized Burn Ratio",
            IndexCategory.BURN, "(NIR-SWIR2)/(NIR+SWIR2)",
            ("nir", "swir2"), (-1, 1), _ALL,
            lambda img: _nd(img, "nir", "swir2", "NBR"),
            "Burn severity mapping.", "Key & Benson, 2006"))

        R(SpectralIndex("BAI", "Burned Area Index",
            IndexCategory.BURN, "1/((0.1-Red)^2+(0.06-NIR)^2)",
            ("red", "nir"), (0, 500), _ALL,
            lambda img: _expr(img,
                "1.0/(pow(0.1-RED,2)+pow(0.06-NIR,2))",
                {"RED": "red", "NIR": "nir"}, "BAI"),
            "Charcoal spectral signature.", "Martin, 1998"))

        # =================== THERMAL =======================================

        R(SpectralIndex("EMISSIVITY", "NDVI-threshold Emissivity",
            IndexCategory.THERMAL, "NDVI-threshold model",
            ("nir", "red"), (0.9, 1.0), _LANDSAT,
            lambda img: _compute_emissivity(img),
            "For LST retrieval.", "Sobrino et al., 2004"))

        # =================== COMPOSITE =====================================

        R(SpectralIndex("TC_BRIGHTNESS", "Tasseled Cap Brightness",
            IndexCategory.COMPOSITE, "TC axis 1",
            ("blue", "green", "red", "nir", "swir1", "swir2"),
            (-1, 1), _ALL,
            lambda img: _tasseled_cap(img, "brightness"),
            "Soil/impervious reflectance.", "Kauth & Thomas, 1976"))

        R(SpectralIndex("TC_GREENNESS", "Tasseled Cap Greenness",
            IndexCategory.COMPOSITE, "TC axis 2",
            ("blue", "green", "red", "nir", "swir1", "swir2"),
            (-1, 1), _ALL,
            lambda img: _tasseled_cap(img, "greenness"),
            "Vegetation signal.", "Kauth & Thomas, 1976"))

        R(SpectralIndex("TC_WETNESS", "Tasseled Cap Wetness",
            IndexCategory.COMPOSITE, "TC axis 3",
            ("blue", "green", "red", "nir", "swir1", "swir2"),
            (-1, 1), _ALL,
            lambda img: _tasseled_cap(img, "wetness"),
            "Moisture contrast.", "Kauth & Thomas, 1976"))


# ---------------------------------------------------------------------------
# Global registry
# ---------------------------------------------------------------------------

REGISTRY = IndexRegistry()


# ---------------------------------------------------------------------------
# IndexCalculator
# ---------------------------------------------------------------------------

class IndexCalculator:
    """
    Compute spectral indices on Earth Engine images.

    Parameters
    ----------
    aoi : ee.Geometry or ee.FeatureCollection
        Study area.
    config : Configuration
        Project configuration.
    registry : IndexRegistry, optional
        Custom registry. Defaults to the global REGISTRY.
    """

    def __init__(self, aoi: Any, config: Any,
                 registry: Optional[IndexRegistry] = None) -> None:
        self.aoi = aoi
        self.config = config
        self.registry = registry or REGISTRY

    def harmonise_bands(self, image: ee.Image, sensor: Union[Sensor, str]) -> ee.Image:
        """Rename native bands to harmonised names if needed."""
        if isinstance(sensor, str):
            sensor = Sensor(sensor)
        band_names = image.bandNames().getInfo()
        harmonised = {"blue", "green", "red", "nir", "swir1", "swir2"}
        if harmonised.issubset(set(band_names)):
            return image
        bmap = BAND_MAPS.get(sensor, {})
        from_b = [b for b in bmap if b in band_names]
        to_b = [bmap[b] for b in from_b]
        if from_b:
            return image.select(from_b, to_b)
        return image

    def compute(self, image: ee.Image, index_name: str,
                sensor: Optional[Union[Sensor, str]] = None,
                clip: bool = True,
                mask_oor: bool = True) -> ee.Image:
        """Compute a single index."""
        idx = self.registry.get(index_name)
        if sensor is not None:
            s = Sensor(sensor) if isinstance(sensor, str) else sensor
            if not idx.supports(s):
                raise IndexConfigError(
                    f"{idx.name} not available for {s.value}. "
                    f"Needs: {[s.value for s in idx.sensors]}")
            image = self.harmonise_bands(image, s)
        result = idx.compute(image)
        if mask_oor:
            lo, hi = idx.valid_range
            result = result.updateMask(result.gte(lo).And(result.lte(hi)))
        if clip:
            result = result.clip(self.aoi)
        return result

    def compute_batch(self, image: ee.Image,
                      index_names: Sequence[str],
                      sensor: Optional[Union[Sensor, str]] = None,
                      as_stack: bool = True) -> Union[ee.Image, Dict[str, ee.Image]]:
        """Compute multiple indices."""
        results: Dict[str, ee.Image] = {}
        for name in index_names:
            try:
                results[name] = self.compute(image, name, sensor=sensor)
            except (IndexConfigError, KeyError) as exc:
                LOG.warning("Skipping %s: %s", name, exc)
        if as_stack and results:
            stack = list(results.values())[0]
            for b in list(results.values())[1:]:
                stack = stack.addBands(b)
            return stack
        return results

    def default_indices(self, sensor: Union[Sensor, str]) -> List[str]:
        """Standard index set for a sensor."""
        s = Sensor(sensor) if isinstance(sensor, str) else sensor
        base = [
            "NDVI", "EVI", "EVI2", "SAVI", "MSAVI", "GNDVI",
            "NDWI", "MNDWI",
            "NDBI", "UI", "BUI", "IBI",
            "BSI", "DBSI",
            "NDMI", "NMDI",
            "FVC", "ISA",
            "NBR",
            "TC_BRIGHTNESS", "TC_GREENNESS", "TC_WETNESS",
        ]
        if s.is_sentinel:
            base += ["NDRE", "IRECI", "CIRE"]
        return base

    def build_feature_stack(self, image: ee.Image,
                            sensor: Union[Sensor, str],
                            include_thermal: bool = False,
                            include_terrain: bool = False,
                            custom: Optional[List[str]] = None) -> ee.Image:
        """Build multi-band feature stack for classification."""
        s = Sensor(sensor) if isinstance(sensor, str) else sensor
        idx_names = custom or self.default_indices(s)
        if include_thermal and s.has_thermal:
            idx_names += ["EBBI", "NDBAI", "EMISSIVITY"]
        stack = image
        idx_stack = self.compute_batch(image, idx_names, sensor=s, as_stack=True)
        if isinstance(idx_stack, ee.Image):
            stack = stack.addBands(idx_stack)
        if include_terrain:
            srtm = ee.Image("USGS/SRTMGL1_003").clip(self.aoi)
            terrain = ee.Terrain.products(srtm).select(["elevation", "slope", "aspect"])
            stack = stack.addBands(terrain)
        return stack

    def zonal_stats(self, index_image: ee.Image, index_name: str,
                    scale: int = 30) -> Dict[str, Any]:
        """Mean, median, std, min, max, count for an index."""
        stats = index_image.reduceRegion(
            reducer=(ee.Reducer.mean()
                     .combine(ee.Reducer.median(), sharedInputs=True)
                     .combine(ee.Reducer.stdDev(), sharedInputs=True)
                     .combine(ee.Reducer.minMax(), sharedInputs=True)
                     .combine(ee.Reducer.count(), sharedInputs=True)),
            geometry=self.aoi, scale=scale,
            maxPixels=1e10, bestEffort=True,
        ).getInfo()
        return {"index": index_name, **stats}


def format_registry_summary(registry: Optional[IndexRegistry] = None) -> str:
    """Multi-line summary of available indices."""
    reg = registry or REGISTRY
    lines = [f"Index Registry — {len(reg)} indices", "=" * 55]
    for cat, names in sorted(reg.categories().items()):
        lines.append(f"\n{cat.upper()} ({len(names)}):")
        for n in sorted(names):
            idx = reg.get(n)
            sensors = ", ".join(sorted(s.value for s in idx.sensors))
            lines.append(f"  {n:<18} [{sensors}]  {idx.full_name}")
    return "\n".join(lines)