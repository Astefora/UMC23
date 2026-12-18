"""Command line entry point.

    python -m urban_monitoring init       [--root DIR]
    python -m urban_monitoring validate   [--root DIR] [--start 2020 --end 2024]
    python -m urban_monitoring template   [--root DIR] [--rows 30]
    python -m urban_monitoring plan       [--root DIR] [--mode test|historical|update]
    python -m urban_monitoring selftest

None of these require Earth Engine credentials except ``validate``, which will
report the GEE checks as failures and continue rather than exiting.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .configuration import Configuration, ConfigurationError
from .logging_setup import setup_logging
from .version import __version__


def _config(args) -> Configuration:
    config = Configuration(args.root)
    config.load_all()
    return config


def cmd_init(args) -> int:
    config = _config(args)
    config.ensure_output_dirs()
    print(f"project root : {config.project_root}")
    for name, source in config.loaded_from.items():
        print(f"  {name:<14} {source}")
    print("\noutput directories:")
    for theme, path in config.ensure_output_dirs().items():
        print(f"  {theme:<24} {path}")
    return 0


def cmd_validate(args) -> int:
    from .validation import SystemValidator

    config = _config(args)
    aoi = None
    if not args.skip_aoi:
        try:
            from .aoi import AOIManager

            aoi = AOIManager(config.get("aoi.path", "data/Addis_Ababa.shp"), config).load()
        except Exception as exc:  # noqa: BLE001
            print(f"study area unavailable: {exc}", file=sys.stderr)

    validator = SystemValidator(config, aoi=aoi, require_gee=not args.no_gee)
    report = validator.validate_all(start_year=args.start, end_year=args.end)
    return 0 if report.ok else 1


def cmd_template(args) -> int:
    from .lulc import ReferenceData

    config = _config(args)
    path = config.resolve(config.get("analysis.reference_path", "data/reference/training_points.gpkg"))
    ReferenceData.write_template(path, config, rows=args.rows)
    print(f"reference template written: {path}")
    print("Digitise points in QGIS, keeping the 'class' values in the picklist,")
    print("then set analysis.reference_source: file in config/config.yaml.")
    return 0


def cmd_plan(args) -> int:
    from .control import RunPlan

    config = _config(args)
    plan = {
        "test": RunPlan.test,
        "historical": RunPlan.historical,
        "update": lambda: RunPlan.update(args.start, args.end),
    }[args.mode]()
    if args.mode != "update":
        plan.start_year = args.start if args.start else plan.start_year
        plan.end_year = args.end if args.end else plan.end_year
    print(plan.as_text())
    errors, _ = plan.validate(config)
    return 1 if errors else 0


def cmd_selftest(_args) -> int:
    import subprocess

    tests = Path(__file__).resolve().parent.parent / "tests"
    if not tests.exists():
        print(f"no tests directory at {tests}", file=sys.stderr)
        return 1
    return subprocess.call([sys.executable, "-m", "pytest", "-q", str(tests)])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="urban_monitoring",
        description="Addis Ababa Urban Dynamics Monitoring Framework",
    )
    parser.add_argument("--version", action="version", version=f"urban_monitoring {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(sub_parser, root_default="."):
        sub_parser.add_argument("--root", default=root_default, help="project root directory")

    init = sub.add_parser("init", help="create config files and output directories")
    common(init)
    init.set_defaults(func=cmd_init)

    validate = sub.add_parser("validate", help="run the pre-flight system validation")
    common(validate)
    validate.add_argument("--start", type=int, default=2020)
    validate.add_argument("--end", type=int, default=2024)
    validate.add_argument("--no-gee", action="store_true", help="skip Earth Engine checks")
    validate.add_argument("--skip-aoi", action="store_true", help="skip study area loading")
    validate.set_defaults(func=cmd_validate)

    template = sub.add_parser("template", help="write a reference-data template for QGIS")
    common(template)
    template.add_argument("--rows", type=int, default=30)
    template.set_defaults(func=cmd_template)

    plan = sub.add_parser("plan", help="show what a run would process")
    common(plan)
    plan.add_argument("--mode", choices=("test", "historical", "update"), default="test")
    plan.add_argument("--start", type=int, default=0)
    plan.add_argument("--end", type=int, default=0)
    plan.set_defaults(func=cmd_plan)

    selftest = sub.add_parser("selftest", help="run the bundled pytest suite")
    selftest.set_defaults(func=cmd_selftest)

    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging("INFO")
    try:
        return args.func(args)
    except ConfigurationError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
