"""Generate notebooks/00_master_workflow.ipynb.

Kept as a script so the notebook stays in sync with the package and can be
regenerated after an API change.
"""

from __future__ import annotations

import json
from pathlib import Path

MD = "markdown"
CODE = "code"


def md(text: str):
    return {"cell_type": MD, "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text: str):
    return {"cell_type": CODE, "metadata": {}, "execution_count": None,
            "outputs": [], "source": text.splitlines(keepends=True)}


CELLS = [
md("""# Addis Ababa Urban Dynamics Monitoring — master workflow

A thin driver over the `urban_monitoring` package. All logic lives in the
package and is covered by the test suite; this notebook configures a run,
executes it and renders the reports.

**Sections**

1. Environment and configuration
2. Earth Engine
3. Study area
4. Pre-flight validation
5. Run plan
6. Reference data
7. Imagery: composites and feature stacks
8. LULC classification and accuracy
9. Change detection and urban expansion
10. Land surface temperature and urban heat island
11. Air quality
12. Integrated environmental pressure
13. Trends
14. Figures
15. Reports
16. Storage
17. Incremental update

Run the cells in order. Sections 7 onwards need Earth Engine credentials; the
earlier sections run without them.""")
,
md("""## 1. Environment and configuration""")
,
code("""%load_ext autoreload
%autoreload 2

import sys
from pathlib import Path

# Make the package importable when the notebook runs from notebooks/.
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from urban_monitoring.version import __version__
from urban_monitoring.logging_setup import setup_logging
from urban_monitoring.configuration import Configuration

print(f"urban_monitoring {__version__}")
print(f"project root: {ROOT}")""")
,
code("""# Point this at your project root if it is not the current directory.
# PROJECT_ROOT = Path(r"C:\\Users\\HP\\Desktop\\Urban Project")
PROJECT_ROOT = ROOT

CONFIG = Configuration(PROJECT_ROOT).load_all()
print(CONFIG.summary())""")
,
code("""# Logging goes to the console and to outputs/logs/run.log.
LOG = setup_logging(
    CONFIG.get("logging.level", "INFO"),
    log_file=PROJECT_ROOT / CONFIG.get("logging.file", "outputs/logs/run.log"),
    force=True,
)
CONFIG.ensure_output_dirs()""")
,
md("""## 2. Earth Engine

`URBAN_GEE_PROJECT` (or `gee.project` in `config/config.yaml`) sets the Cloud
project used for quota. Google recommends passing an explicit project rather
than relying on the shared default.""")
,
code("""from urban_monitoring.gee import authenticate_and_initialize, verify_connection

GEE_OK = authenticate_and_initialize(project=CONFIG.get("gee.project"))
if GEE_OK:
    verify_connection()
else:
    print("Earth Engine is not available. Sections 7 onwards will be skipped.")""")
,
md("""## 3. Study area

Drop your boundary at `data/Addis_Ababa.shp` (or set `aoi.path` in
`config/config.yaml`). A GeoPackage or GeoJSON works equally well.

The boundary is simplified before it is sent to Earth Engine: detailed
administrative polygons routinely exceed the API's geometry complexity limit.""")
,
code("""from urban_monitoring.aoi import AOIManager, AOIError

AOI = None
try:
    AOI = AOIManager(CONFIG.get("aoi.path"), CONFIG).load()
    print(AOI.summarise().as_text())
except AOIError as exc:
    print(f"Study area unavailable:\\n{exc}")""")
,
code("""AOI_EE = AOI.to_ee(simplify_m=100) if AOI is not None else None
AOI_EE""")
,
md("""## 4. Pre-flight validation

This is the check the previous version of this notebook told you to run but
never defined. It reports failures and keeps going rather than terminating the
kernel, so you see everything that is wrong at once.""")
,
code("""from urban_monitoring.validation import SystemValidator

VALIDATOR = SystemValidator(CONFIG, project_root=PROJECT_ROOT, aoi=AOI, require_gee=GEE_OK)
VALIDATION = VALIDATOR.validate_all(start_year=2020, end_year=2024)
VALIDATION.ok""")
,
md("""## 5. Run plan

Pick one mode. `plan.as_text()` shows the errors and warnings; `plan.coverage()`
lists the exact collections and date windows that will be queried, with each
mission clipped to its real availability — which is how you spot a request that
would silently return nothing.""")
,
code("""from urban_monitoring.control import RunPlan

# PLAN = RunPlan.test()                     # 2022-2023, no downloads, no reports
PLAN = RunPlan.historical(1995, 2024)       # full archive
# PLAN = RunPlan.update(2024, 2025)         # since the last registered product

# Trim it while you are developing:
PLAN.themes.update({
    "air_quality": False,
    "air_quality_hotspots": False,
    "environmental_pressure": False,
    "time_series": False,
})
PLAN.exclude_l7_slc_off = True   # drop SLC-off Landsat 7 for area statistics

ERRORS, WARNINGS = PLAN.validate(CONFIG)
print(PLAN.as_text())""")
,
code("""import pandas as pd
pd.DataFrame(PLAN.coverage())""")
,
md("""## 6. Reference data

**This section decides whether the classification means anything.**

The classifier will not train without reference data. Two sources:

* `analysis.reference_source: worldcover` — ESA WorldCover v200 (2021),
  remapped onto the project class scheme and sampled with equal counts per
  class. A 2021 snapshot, so it is the wrong reference for a 1995
  classification and the classifier will say so.
* `analysis.reference_source: file` — your own digitised points. Generate a
  template with `python -m urban_monitoring template`, digitise in QGIS, and
  switch the setting.""")
,
code("""from urban_monitoring.lulc import ReferenceData, ReferenceDataError

REFERENCE = None
if AOI_EE is not None:
    try:
        REFERENCE = ReferenceData.build(AOI_EE, CONFIG)
        print(f"source: {REFERENCE.source}, reference year: {REFERENCE.year}")
        print("counts per class:", REFERENCE.class_counts())
        for warning in REFERENCE.check_balance():
            print("  !", warning)
    except ReferenceDataError as exc:
        print(f"No reference data:\\n{exc}")""")
,
code("""# Optional: write a template to digitise your own points.
# ReferenceData.write_template(
#     CONFIG.resolve(CONFIG.get("analysis.reference_path")), CONFIG, rows=40
# )""")
,
md("""## 7. Imagery: composites and feature stacks

Each Landsat mission is harmonised by explicit `select().rename()`, so the
19-band Landsat 5/7 layout cannot misalign the way a positional rename did.
Composites are restricted to the dry season by default — cloud cover in the
June–September rains leaves too few usable scenes for a stable median.""")
,
code("""from urban_monitoring.satellite import SatelliteProcessor

PROC = SatelliteProcessor(AOI_EE, CONFIG) if AOI_EE is not None else None
COMPOSITES, STACKS = {}, {}""")
,
code("""if PROC is not None and PLAN.sensors.get("landsat"):
    LANDSAT = PROC.landsat_collection(
        start=f"{PLAN.start_year}-01-01",
        end=f"{PLAN.end_year + 1}-01-01",
        cloud_threshold=PLAN.cloud_threshold,
        exclude_l7_slc_off=PLAN.exclude_l7_slc_off,
    )
    print("scenes:", LANDSAT.size().getInfo())

    COMPOSITES = PROC.annual_composites(
        LANDSAT,
        PLAN.start_year,
        PLAN.end_year,
        reducer=PLAN.reducer,
        season=PLAN.season,
    )
    print("composites:", sorted(COMPOSITES))""")
,
code("""if COMPOSITES:
    for year, composite in COMPOSITES.items():
        STACKS[year] = PROC.build_feature_stack(composite, include_terrain=True)
    print("feature bands:", PROC.feature_bands(STACKS[sorted(STACKS)[-1]]))""")
,
code("""# Sentinel-2, if the window reaches 2015-06-23.
if PROC is not None and PLAN.sensors.get("sentinel2") and PLAN.end_year >= 2016:
    S2 = PROC.sentinel2_collection(
        f"{max(PLAN.start_year, 2015)}-01-01",
        f"{PLAN.end_year + 1}-01-01",
        cloud_threshold=PLAN.cloud_threshold,
    )
    print("Sentinel-2 scenes:", S2.size().getInfo())""")
,
md("""## 8. LULC classification and accuracy

Training and validation are split **stratified per class** from the reference
data, and the confusion matrix is computed on the held-out half. If kappa comes
back below 0.4 the framework says so and tells you not to publish the areas.""")
,
code("""from urban_monitoring.lulc import LULCClassifier

CLF = LULCClassifier(AOI_EE, CONFIG) if AOI_EE is not None else None
CLASSIFIED, AREAS, ACCURACY = {}, {}, {}""")
,
code("""if CLF is not None and REFERENCE is not None and STACKS:
    for year, stack in STACKS.items():
        classified, info = CLF.classify(
            stack, year, reference=REFERENCE, sensor="landsat",
            scale=CONFIG.get("processing.scale", 30),
        )
        CLASSIFIED[year] = classified
        AREAS[year] = CLF.class_areas(classified, year)
        print(CLF.format_areas(AREAS[year]))""")
,
code("""# Accuracy on the held-out reference half.
if CLF is not None and REFERENCE is not None and CLASSIFIED:
    _, VALIDATION_SET = REFERENCE.split()
    year = sorted(CLASSIFIED)[-1]
    ACCURACY[year] = CLF.accuracy(CLASSIFIED[year], VALIDATION_SET)
    print(CLF.format_accuracy(ACCURACY[year]))""")
,
code("""# Interactive map, if geemap is installed.
if CLASSIFIED and CONFIG.get("gee.project") is not None:
    try:
        import geemap

        year = sorted(CLASSIFIED)[-1]
        MAP = geemap.Map(center=[9.0, 38.75], zoom=11)
        MAP.addLayer(
            CLASSIFIED[year],
            {"min": min(CONFIG.class_values), "max": max(CONFIG.class_values),
             "palette": CONFIG.class_palette},
            f"LULC {year}",
        )
        MAP.addLayer(AOI_EE, {"color": "black"}, "AOI")
        MAP
    except ImportError:
        print("geemap not installed; skipping the interactive map")""")
,
md("""## 9. Change detection and urban expansion

The transition matrix comes from a single frequency histogram over
`from x 100 + to`, not one reduction per cell.""")
,
code("""from urban_monitoring.lulc import LULCChangeDetector

CHG = LULCChangeDetector(AOI_EE, CONFIG) if AOI_EE is not None else None
CHANGE, EXPANSION_MAP, EXPANSION = None, None, None""")
,
code("""if CHG is not None and len(CLASSIFIED) >= 2 and PLAN.themes.get("lulc_change"):
    years = sorted(CLASSIFIED)
    y1, y2 = years[0], years[-1]
    CHANGE = CHG.transition_matrix(CLASSIFIED[y1], CLASSIFIED[y2], y1, y2)
    print(CHG.format_transitions(CHANGE))
    print()
    print(CHG.annual_rates(CHANGE["change_stats"], y1, y2).to_string(index=False))""")
,
code("""if CHG is not None and len(CLASSIFIED) >= 2 and PLAN.themes.get("urban_expansion"):
    years = sorted(CLASSIFIED)
    y1, y2 = years[0], years[-1]
    EXPANSION_MAP, EXPANSION = CHG.urban_expansion(CLASSIFIED[y1], CLASSIFIED[y2], y1, y2)
    for key, value in EXPANSION.items():
        print(f"  {key:<24} {value}")""")
,
md("""## 10. Land surface temperature and urban heat island

Landsat only — Sentinel-2 has no thermal instrument. Collection 2 Level-2
`ST_B*` is already surface temperature, so no second emissivity correction is
applied. `qc()` checks the result against a plausible range for the region; a
composite at −100 °C means the thermal band was mislabelled.""")
,
code("""from urban_monitoring.lst import LSTProcessor
from urban_monitoring.uhi import UHIAnalyzer, UHIError

LST_PROC = LSTProcessor(AOI_EE, CONFIG) if AOI_EE is not None else None
UHI_AN = UHIAnalyzer(AOI_EE, CONFIG) if AOI_EE is not None else None
LST, LST_STATS, UHI, UHI_DIAG, HOTSPOTS = {}, {}, {}, {}, {}""")
,
code("""if LST_PROC is not None and STACKS and PLAN.themes.get("lst"):
    for year, composite in COMPOSITES.items():
        lst = LST_PROC.calculate_lst(composite, mission="L8", is_surface_temperature=True)
        LST[year] = lst
        LST_STATS[year] = LST_PROC.qc(lst, scale=CONFIG.get("processing.scale", 30))
        LST_STATS[year]["year"] = year
        print(LST_PROC.format_statistics(LST_STATS[year]))""")
,
code("""if UHI_AN is not None and LST and CLASSIFIED and PLAN.themes.get("uhi"):
    for year in sorted(set(LST) & set(CLASSIFIED)):
        try:
            raster, diagnostics = UHI_AN.calculate_uhi(
                LST[year], CLASSIFIED[year], method="urban_rural_difference"
            )
            UHI[year] = raster
            UHI_DIAG[year] = diagnostics
        except UHIError as exc:
            print(f"{year}: {exc}")""")
,
code("""if UHI_AN is not None and UHI and PLAN.themes.get("uhi_hotspots"):
    for year, raster in UHI.items():
        HOTSPOTS[year] = UHI_AN.hotspot_areas(
            UHI_AN.hotspots(raster, method="local_zscore", radius_m=1000)
        )
        print(year, HOTSPOTS[year])""")
,
md("""## 11. Air quality

Sentinel-5P vertical **column** amounts, from 2018-07-10. Not ground-level
concentrations, and not comparable against air quality guideline values.""")
,
code("""from urban_monitoring.air_quality import AirQualityProcessor

AQ = AirQualityProcessor(AOI_EE, CONFIG) if AOI_EE is not None else None
AQ_STATS, AQ_SERIES = [], {}""")
,
code("""if AQ is not None and PLAN.sensors.get("air_quality") and PLAN.end_year >= 2018:
    start, end = f"{max(PLAN.start_year, 2018)}-07-10", f"{PLAN.end_year + 1}-01-01"
    for product in ("NO2", "CO", "AER_AI"):
        composite = AQ.composite(product, start, end, reducer="median", min_qa=0.5)
        if composite is None:
            continue
        stats = AQ.statistics(composite, product)
        AQ_STATS.append(stats)
        print(AQ.format_statistics(stats))
        AQ_SERIES[product] = AQ.monthly_series(product, start, end)""")
,
md("""## 12. Integrated environmental pressure

An ordinal 0–100 composite. The weights are expert judgement, not fitted
parameters, so the sensitivity analysis is part of the result, not an
afterthought.""")
,
code("""from urban_monitoring.pressure import EnvironmentalPressureAnalyzer, PressureError

EPA = EnvironmentalPressureAnalyzer(AOI_EE, CONFIG) if AOI_EE is not None else None
PRESSURE, PRESSURE_CLASSES, PRESSURE_DIAG, SENSITIVITY = None, None, None, None""")
,
code("""if EPA is not None and PLAN.themes.get("environmental_pressure"):
    year = sorted(STACKS)[-1] if STACKS else None
    if year is not None:
        indicators = {
            "lst": LST.get(year),
            "uhi": UHI.get(year),
            "ndbi": STACKS[year].select("NDBI"),
            "ndvi": STACKS[year].select("NDVI"),
        }
        try:
            PRESSURE, PRESSURE_CLASSES, PRESSURE_DIAG = EPA.calculate(indicators)
            print(EPA.format_summary(PRESSURE_DIAG))
        except PressureError as exc:
            print(f"pressure index unavailable: {exc}")""")
,
code("""if EPA is not None and PRESSURE_DIAG is not None:
    SENSITIVITY = EPA.sensitivity({
        "lst": LST[sorted(LST)[-1]],
        "uhi": UHI.get(sorted(LST)[-1]),
        "ndbi": STACKS[sorted(STACKS)[-1]].select("NDBI"),
        "ndvi": STACKS[sorted(STACKS)[-1]].select("NDVI"),
    })
    SENSITIVITY""")
,
md("""## 13. Trends

Theil-Sen alongside OLS, Mann-Kendall with tie correction, and a p-value
adjusted for serial correlation. A trend is only called significant when all
three agree — disagreement is itself reported.""")
,
code("""from urban_monitoring.time_series import TimeSeriesAnalyzer, TrendError

TSA = TimeSeriesAnalyzer(AOI_EE, CONFIG) if AOI_EE is not None else None
SERIES, TRENDS = {}, None""")
,
code("""if TSA is not None and LANDSAT is not None and PLAN.themes.get("time_series"):
    for band in ("NDVI", "NDBI", "MNDWI"):
        try:
            SERIES[band] = TSA.extract(
                PROC.add_indices(LANDSAT), band, PLAN.start_year, PLAN.end_year,
                label=band, season=PLAN.season,
            )
        except Exception as exc:
            print(f"{band}: {exc}")
    if SERIES:
        TRENDS = TSA.change_table(SERIES)
        TRENDS""")
,
md("""## 14. Figures""")
,
code("""from urban_monitoring import plotting

FIG_DIR = CONFIG.output_dir("figures")

if AREAS:
    plotting.class_area_bars(AREAS[sorted(AREAS)[-1]], FIG_DIR / "class_areas.png")
if CHANGE:
    plotting.transition_heatmap(CHANGE, FIG_DIR / "transitions.png")
if EXPANSION:
    plotting.urban_expansion_bars(EXPANSION, FIG_DIR / "urban_expansion.png")
if SERIES:
    plotting.time_series_grid(SERIES, FIG_DIR / "time_series.png")
if SENSITIVITY is not None:
    plotting.sensitivity_bars(SENSITIVITY, FIG_DIR / "sensitivity.png")
sorted(p.name for p in FIG_DIR.glob("*.png"))""")
,
md("""## 15. Reports

Self-contained HTML — inline CSS, no external assets.""")
,
code("""from urban_monitoring.reporting import ReportGenerator

REPORTS = ReportGenerator(PROJECT_ROOT, CONFIG)
WRITTEN = []""")
,
code("""if AREAS:
    year = sorted(AREAS)[-1]
    WRITTEN.append(REPORTS.lulc_report(AREAS[year], ACCURACY.get(year), year))
if CHANGE:
    WRITTEN.append(REPORTS.change_report(CHANGE))
if EXPANSION:
    WRITTEN.append(REPORTS.urban_expansion_report(EXPANSION))
if LST_STATS:
    year = sorted(LST_STATS)[-1]
    WRITTEN.append(REPORTS.lst_uhi_report(
        LST_STATS[year], UHI_DIAG.get(year), HOTSPOTS.get(year), year))
if AQ_STATS:
    WRITTEN.append(REPORTS.air_quality_report(
        AQ_STATS, f"{PLAN.start_year}-{PLAN.end_year}", series=AQ_SERIES or None))
if PRESSURE_DIAG:
    WRITTEN.append(REPORTS.pressure_report(PRESSURE_DIAG, SENSITIVITY))""")
,
code("""RESULTS = {
    "lulc_change": CHANGE,
    "urban_expansion": EXPANSION,
    "lst": LST_STATS.get(sorted(LST_STATS)[-1]) if LST_STATS else None,
    "uhi": UHI_DIAG.get(sorted(UHI_DIAG)[-1]) if UHI_DIAG else None,
    "env_pressure": PRESSURE_DIAG,
    "accuracy": ACCURACY.get(sorted(ACCURACY)[-1]) if ACCURACY else None,
    "trends": TRENDS,
}
WRITTEN.append(REPORTS.integrated_report({k: v for k, v in RESULTS.items() if v}))
for path in WRITTEN:
    print(path)""")
,
md("""## 16. Storage

Local download is a synchronous `computePixels` write. `export_async` starts a
Drive task. `drive.export` is gated on `storage.drive.enabled`. All three return
`(path, task)`.""")
,
code("""from urban_monitoring.storage import DriveExportManager, LocalDownloadManager, ProductCatalog

CATALOG = ProductCatalog(PROJECT_ROOT, CONFIG)
DOWNLOADS = LocalDownloadManager(PROJECT_ROOT, CONFIG, CATALOG)
DRIVE = DriveExportManager(PROJECT_ROOT, CONFIG, CATALOG)
print(f"registered products: {sum(CATALOG.counts().values())}")
print(f"drive export: {'enabled' if DRIVE.enabled else 'disabled'}")""")
,
code("""if PLAN.download_local and CLASSIFIED:
    year = sorted(CLASSIFIED)[-1]
    pid = f"LULC_LANDSAT_CLASSIFICATION_{year}"
    path, task = DOWNLOADS.download(
        pid, CLASSIFIED[year], theme="lulc", sensor="landsat", year=year,
        geometry=AOI_EE,
    )
    print(path)""")
,
code("""# Drive export — only runs when storage.drive.enabled is true.
# if PLAN.export_drive and CLASSIFIED:
#     year = sorted(CLASSIFIED)[-1]
#     DRIVE.export(f"LULC_LANDSAT_CLASSIFICATION_{year}", CLASSIFIED[year],
#                  geometry=AOI_EE, theme="lulc", sensor="landsat", year=year)""")
,
md("""## 17. Incremental update

`UPDATE` mode extends the archive from the most recent registered product rather
than reprocessing everything. The catalogue's `latest_end_date` is the cursor.""")
,
code("""latest = {sensor: CATALOG.latest_end_date(sensor)
          for sensor in ("landsat", "sentinel2", "sentinel5p")}
print("most recent registered product per sensor:")
for sensor, date in latest.items():
    print(f"  {sensor:<12} {date or 'nothing registered'}")

if latest["landsat"]:
    NEXT = RunPlan.update(int(latest["landsat"][:4]), None)
    print(NEXT.as_text())""")
,
md("""---

## Notes

* **Nothing is fabricated.** If reference data is missing the classifier raises
  rather than training on random labels. If kappa is poor the reports say so.
  If an indicator is missing the pressure index renormalises and records which
  indicators were dropped.
* **Air quality figures are column amounts.** Not exposure, not comparable
  against guideline values.
* **The pressure index is ordinal.** Its absolute value means nothing; only
  comparisons within one run using the same weights are valid.
* **Landsat 7 after 2003-05-31** loses about 22% of each scene to the SLC
  failure. Set `exclude_l7_slc_off=True` for area statistics.
"""),
]


def main() -> Path:
    notebook = {
        "cells": CELLS,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.9"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out = Path(__file__).resolve().parent.parent / "notebooks" / "00_master_workflow.ipynb"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(notebook, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out} ({len(CELLS)} cells)")
    return out


if __name__ == "__main__":
    main()
