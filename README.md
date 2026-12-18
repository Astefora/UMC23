# Addis Ababa Urban Dynamics Monitoring Framework

Near-real-time monitoring of land cover change, urban expansion, surface
temperature, the urban heat island, air quality and integrated environmental
pressure for Addis Ababa, Ethiopia, built on Google Earth Engine.

Version 2.0.0. This is a rewrite of the `00_MASTER_URBAN_DYNAMICS_MONITORING.ipynb`
notebook into a real package with a thin notebook driver on top.

## Study scope

This project develops a unified, near-real-time urban environmental monitoring
framework for Addis Ababa, Ethiopia. The scope is defined across three linked
domains:

- **Urban expansion:** multi-source satellite assessment of land-use/land-cover
	dynamics and spatial-temporal change.
- **Urban heat island (UHI):** land surface temperature patterns, heat
	intensity, and diurnal and seasonal variation where observations support it.
- **Air quality (AQ):** PM2.5, NO2, and SO2 monitoring from satellite-derived
	estimates and available ground-based observations.

The spatial scope covers the entire Addis Ababa administrative boundary, with
intra-urban analysis for sub-cities, major transport corridors, and industrial
zones. The temporal scope combines a 20-year historical analysis window
(2006-2025) with 2026 near-real-time updates for current urban change, UHI
fluctuations, and air-pollution episodes. Sensor availability is reported
explicitly when a product does not cover the full historical window.

---

## Layout

```
addis_urban_monitoring/
├── config/                    # YAML configuration (created on first run)
│   ├── config.yaml            #   processing, analysis, pressure weights
│   ├── classes.yaml           #   the six LULC classes
│   ├── storage.yaml           #   local layout, Drive export gate
│   └── sensors.yaml           #   sensor start years
├── data/
│   ├── Addis_Ababa.shp        #   your study area boundary
│   └── reference/             #   training/validation reference data
├── urban_monitoring/          # the package
│   ├── configuration.py       #   config loading + validation
│   ├── sensors.py             #   collections, band maps, QA masks, date windows
│   ├── satellite.py           #   harmonisation, composites, feature stacks
│   ├── lulc.py                #   reference data, classifier, change detection
│   ├── lst.py                 #   land surface temperature
│   ├── uhi.py                 #   urban heat island + hotspots
│   ├── air_quality.py         #   Sentinel-5P column products
│   ├── pressure.py            #   integrated environmental pressure index
│   ├── time_series.py         #   Theil-Sen, Mann-Kendall, OLS trends
│   ├── storage.py             #   catalogue, local download, Drive export
│   ├── reporting.py           #   self-contained HTML reports
│   ├── validation.py          #   pre-flight checks
│   ├── control.py             #   run planning
│   ├── aoi.py, gee.py, plotting.py, logging_setup.py
│   └── __main__.py            #   CLI
├── notebooks/00_master_workflow.ipynb
├── tests/                     # 131 tests, no GEE credentials needed
└── outputs/                   # products, reports, figures, catalogue
```

---

## Quick start

```bash
pip install -r requirements.txt
cd addis_urban_monitoring

python -m urban_monitoring init        # write config files and output directories
python -m urban_monitoring validate    # pre-flight checks
python -m urban_monitoring plan --mode test
python -m urban_monitoring selftest    # run the bundled test suite
```

Then open `notebooks/00_master_workflow.ipynb`.

`validate` reports the Earth Engine checks as failures and keeps going rather
than exiting, so you can see everything that is wrong at once.

---

## Configuration

Nothing is hard-coded to a machine. The project root resolves in this order:

1. `--root` / the `project_root` argument
2. the `URBAN_PROJECT_ROOT` environment variable
3. the current directory, if it looks like a project root
4. walking up from the installed package

`URBAN_GEE_PROJECT` sets the Cloud project; `URBAN_CLOUD_THRESHOLD` overrides
the cloud filter.

Dotted paths resolve against the YAML files as written:

```python
config.get("storage.drive.enabled")        # from storage.yaml
config.get("analysis.rf_trees")            # from config.yaml
config.get("lulc_classes.1.name")          # from classes.yaml
config.get("sensors.sentinel2.start_year") # from sensors.yaml
```

---

## Reference data

**This is the part that decides whether your results mean anything.**

The classifier refuses to train without reference data and raises
`ReferenceDataError` rather than inventing labels. Two sources are supported:

### ESA WorldCover (default)

Set `analysis.reference_source: worldcover`. WorldCover v200 (2021) is remapped
onto the project class scheme and sampled with equal counts per class.

Caveat, stated plainly: it is a **2021 snapshot**. Using it as reference for a
1995 classification trains the model on contemporary land cover. The classifier
logs an explicit warning with the offset in years. For historical epochs you
need epoch-specific reference data.

### Your own points

```bash
python -m urban_monitoring template    # writes data/reference/training_points.gpkg
```

Digitise in QGIS, keeping the `class` values inside the six-class scheme, then
set `analysis.reference_source: file` in `config/config.yaml`.

Either way, the validation split is **stratified per class** and the confusion
matrix is computed on the held-out half. If kappa comes back below 0.4 the
framework says so in the log and in the report, and tells you not to publish
the area statistics.

---

## Running the workflow

```python
from urban_monitoring.control import RunPlan

plan = RunPlan.test()                    # 2022-2023, no downloads
plan = RunPlan.historical(1995, 2024)    # full archive
plan = RunPlan.update(2024, 2025)        # since the last registered product

errors, warnings = plan.validate(config)
print(plan.as_text())
```

`plan.coverage()` shows exactly which collections and date windows will be
queried, with each mission clipped to its real availability.

---

## Storage

Local download and Drive export are separate, explicit operations.

```python
path, task = manager.download(pid, image, theme="lulc", year=2023)   # synchronous
path, task = manager.export_async(pid, image, theme="lulc")          # Drive task
task = drive.export(pid, image)                                      # gated on config
```

All three return `(path, task)`. Nothing is exported unless you ask, and Drive
export refuses to run at all while `storage.drive.enabled` is false.

The product catalogue is SQLite at `metadata/catalog.sqlite`, with task ids,
checksums and file sizes as real columns.

---

## Tests

```bash
python -m pytest -q
```

131 tests covering configuration, sensor windowing, change-detection arithmetic,
trend estimators, storage bookkeeping, report rendering, validation and run
planning. None require Earth Engine credentials.

---

## What changed from the original notebook

Every item below was found by running the notebook's code, not by reading it.
`urban_monitoring_review/AUDIT.md` in the parent workspace has the full audit.

| # | Original | Now |
|---|---|---|
| 1 | Training labels attached to `randomPoints`, so accuracy was ~19% against a 16.7% random baseline and kappa +0.03 | Real reference data required; refuses to train without it; stratified split; kappa gating |
| 2 | `Configuration.get('storage.…')` returned `None` because `get()` stripped the leading key, so `storage.yaml` was inert | Plain full-path walk; `storage.yaml` works |
| 3 | `if start_year <= 2022 or end_year >= 1999` — always true, so Landsat 7 was merged into every request including 2024 | Windows intersected with each mission's real availability |
| 4 | Positional `rename()` bound `thermal` to `SR_B7` (SWIR2 reflectance) for Landsat 5/7, so LST, NDBI, BSI and the cloud mask were all wrong | Explicit `select().rename()` per mission |
| 5 | A second emissivity correction applied to C02 L2 `ST_B*`, which is already surface temperature | Straight Kelvin→Celsius for L2; single-channel kept for L1 |
| 6 | `download_product` returned `str` on a cache hit and `(str, task)` otherwise | Both paths return `(path, task)` |
| 7 | `export_to_drive` merged metadata backwards, so the status never updated | New values win; task ids are columns |
| 8 | `system_validator.validate_all()` documented but never defined | `urban_monitoring.validation.SystemValidator` |
| 9 | Change report published the literal text `{year_t1}` | Jinja2 context everywhere; tests scan output for leftover braces |
| 10 | 36 sequential `reduceRegion` calls per transition matrix | One `frequencyHistogram` |
| 11 | Air quality reduced at 1000 m against ~3.5×7 km pixels | Native scale per product, `qa_value` filter |
| 12 | `identify_hotspots(method='getis_ord')` was a local z-score, not Gi* | Renamed `local_zscore`, documented as what it is |
| 13 | `rasterio` and `fiona` required but never imported; a miss called `sys.exit(1)` | Optional, reported as absent, never fatal |
| 14 | Min-max normalisation divided by zero on a uniform subset; NDVI inverted onto [0, 2] | Percentile-clipped with a zero-range guard; `(1-NDVI)/2` |
| 15 | Hard-coded `C:\Users\HP\Desktop\Urban Project` | Resolved project root |

Things the audit suspected and were **not** bugs: the single-channel LST formula
(algebraically identical to the reference form, 0.000 K error), `ee.Date(datetime.now())`
(valid in the current API), and `ee.Image(0).where(...)` (works).
