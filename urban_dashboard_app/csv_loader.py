import csv
import math
import random
from datetime import datetime
from pathlib import Path
from django.conf import settings

CSV_FILES = {
    "CO": "data/histograph_excel data/co(2018-2025).csv",
    "NO2": "data/histograph_excel data/no2(2018-2025).csv",
    "O3": "data/histograph_excel data/o3(2018-2025).csv",
    "SO2": "data/histograph_excel data/so2(2018-2025).csv",
}

POLLUTANT_CSV_META = {
    "CO": {"unit": "mol/m²", "max": 0.05, "palette": ["#22c55e", "#eab308", "#f97316", "#dc2626"]},
    "NO2": {"unit": "µmol/m²", "max": 50.0, "palette": ["#22c55e", "#eab308", "#f97316", "#dc2626"]},
    "O3": {"unit": "mol/m²", "max": 0.2, "palette": ["#22c55e", "#eab308", "#f97316", "#dc2626"]},
    "SO2": {"unit": "µmol/m²", "max": 100.0, "palette": ["#22c55e", "#eab308", "#f97316", "#dc2626"]},
    "PM2.5": {"unit": "µg/m³", "max": 150.0, "palette": ["#22c55e", "#eab308", "#f97316", "#dc2626"]},
    "PM10": {"unit": "µg/m³", "max": 250.0, "palette": ["#22c55e", "#eab308", "#f97316", "#dc2626"]},
}

AQ_CENTER = (9.03, 38.74)  # Addis Ababa center


def _get_season(month: int) -> str:
    if month in (12, 1, 2):
        return "Winter"
    elif month in (3, 4, 5):
        return "Spring"
    elif month in (6, 7, 8):
        return "Summer"
    else:
        return "Autumn"


def _get_base_dir():
    try:
        from django.conf import settings
        if hasattr(settings, "BASE_DIR") and settings.BASE_DIR:
            return Path(settings.BASE_DIR)
    except Exception:
        pass
    return Path(__file__).resolve().parent.parent

def load_csv_data(pollutant: str):
    """Load and parse time series CSV for given pollutant."""
    if pollutant not in CSV_FILES:
        return []

    file_path = _get_base_dir() / CSV_FILES[pollutant]
    if not file_path.exists():
        return []

    records = []
    with open(file_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_date = row.get("system:time_start", "").strip()
            raw_val = row.get("Median", "").strip()
            if not raw_date or not raw_val:
                continue

            try:
                # Format example: "11-Jul-18" or "2-Oct-18"
                dt = datetime.strptime(raw_date, "%d-%b-%y")
                val = float(raw_val)
                records.append({
                    "date": dt,
                    "year": dt.year,
                    "month": dt.month,
                    "season": _get_season(dt.month),
                    "val": val,
                    "p25": float(row["p25"]) if row.get("p25", "").strip() else val,
                    "iqr": float(row["IQR"]) if row.get("IQR", "").strip() else val,
                })
            except (ValueError, TypeError):
                continue

    return sorted(records, key=lambda x: x["date"])


def get_csv_trend(pollutant: str):
    """Calculate annual mean trends from real CSV data."""
    records = load_csv_data(pollutant)
    if not records:
        return []

    by_year = {}
    for r in records:
        yr = r["year"]
        by_year.setdefault(yr, []).append(r["val"])

    trends = []
    for yr in sorted(by_year.keys()):
        vals = by_year[yr]
        mean_v = sum(vals) / len(vals)
        trends.append({
            "year": yr,
            "mean": round(mean_v, 4),
            "min": round(min(vals), 4),
            "max": round(max(vals), 4),
            "count": len(vals)
        })
    return trends


def get_csv_seasonal(pollutant: str, year: int):
    """Get seasonal breakdown for a given year from real CSV data."""
    records = load_csv_data(pollutant)
    filtered = [r for r in records if r["year"] == year]

    seasons_data = {}
    for s in ["Winter", "Spring", "Summer", "Autumn"]:
        s_vals = [r["val"] for r in filtered if r["season"] == s]
        if s_vals:
            mean_v = sum(s_vals) / len(s_vals)
            seasons_data[s] = {
                "mean": f"{mean_v:.4f}",
                "min": f"{min(s_vals):.4f}",
                "max": f"{max(s_vals):.4f}",
                "count": len(s_vals)
            }
        else:
            seasons_data[s] = {"mean": "0.0000", "min": "0.0000", "max": "0.0000", "count": 0}

    return seasons_data


def get_csv_statistics(pollutant: str, year: int, season: str):
    """Compute statistics for pollutant, year, season from real CSV data."""
    records = load_csv_data(pollutant)
    filtered = [r for r in records if r["year"] == year and r["season"] == season]

    if not filtered:
        # Fallback to year records
        filtered = [r for r in records if r["year"] == year]

    if not filtered:
        filtered = records

    vals = [r["val"] for r in filtered] if filtered else [0.0]
    mean_v = sum(vals) / len(vals)
    var = sum((v - mean_v) ** 2 for v in vals) / len(vals) if len(vals) > 1 else 0.0

    return {
        "mean": f"{mean_v:.4f}",
        "min": f"{min(vals):.4f}",
        "max": f"{max(vals):.4f}",
        "std": f"{math.sqrt(var):.4f}",
        "count": len(vals)
    }


def get_csv_points(pollutant: str, year: int, season: str, n: int = 400):
    """Generate spatial point distribution anchored around real CSV median concentration."""
    records = load_csv_data(pollutant)
    filtered = [r for r in records if r["year"] == year and r["season"] == season]
    base_val = filtered[0]["val"] if filtered else (records[0]["val"] if records else 15.0)

    pmax = POLLUTANT_CSV_META.get(pollutant, {}).get("max", 50.0)
    norm_val = min(1.0, max(0.05, abs(base_val) / (pmax if pmax > 0 else 1.0)))

    # Seed based on pollutant, year, season
    rng = random.Random(hash(f"{pollutant}_{year}_{season}"))
    points = []
    for _ in range(n):
        r = (rng.random() ** 1.5) * 0.35
        theta = rng.random() * math.pi * 2
        lat = AQ_CENTER[0] + math.cos(theta) * r * (0.7 + rng.random() * 0.6)
        lng = AQ_CENTER[1] + math.sin(theta) * r
        intensity = max(0.0, 1 - r / 0.4) * (0.5 + rng.random() * 0.5) * norm_val * 1.5
        points.append([lat, lng, min(1.0, round(intensity, 4))])

    return points
