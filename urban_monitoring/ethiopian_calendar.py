"""
urban_monitoring.ethiopian_calendar
====================================

Ethiopian calendar conversion and season definitions for temporal analysis.

The Ethiopian calendar (Ge'ez calendar) is 7-8 years behind the Gregorian
calendar and has 13 months (12 months of 30 days + Pagume of 5-6 days).

Ethiopian meteorological seasons
---------------------------------
- Bega (Dry):         October - January   (Tikimt - Tir)
- Belg (Small Rains): February - May      (Yekatit - Ginbot)
- Kiremt (Main Rains): June - September   (Sene - Meskerem)

Sub-seasons used for LST/UHI analysis
---------------------------------------
- Bega Early:   October - November
- Bega Peak:    December - January
- Belg Onset:   February - March
- Belg Peak:    April - May
- Kiremt Onset: June - July
- Kiremt Peak:  August - September
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional, Tuple

LOG = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Ethiopian Month Names
# ---------------------------------------------------------------------------
ETHIOPIAN_MONTHS = {
    1: "Meskerem",    # Sep 11 - Oct 10
    2: "Tikimt",      # Oct 11 - Nov 9
    3: "Hidar",       # Nov 10 - Dec 9
    4: "Tahsas",      # Dec 10 - Jan 8
    5: "Tir",         # Jan 9 - Feb 7
    6: "Yekatit",     # Feb 8 - Mar 9
    7: "Megabit",     # Mar 10 - Apr 8
    8: "Miyazya",     # Apr 9 - May 8
    9: "Ginbot",      # May 9 - Jun 7
    10: "Sene",       # Jun 8 - Jul 7
    11: "Hamle",      # Jul 8 - Aug 6
    12: "Nehase",     # Aug 7 - Sep 5
    13: "Pagume",     # Sep 6 - Sep 10 (5-6 days)
}


# ---------------------------------------------------------------------------
# Season Definitions (Gregorian months for GEE filtering)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Season:
    """A named meteorological season with Gregorian month ranges."""
    name: str
    name_amharic: str
    months: Tuple[int, ...]
    description: str
    thermal_regime: str  # 'hot_dry', 'warm_wet', 'cool_dry', etc.


ETHIOPIAN_SEASONS: Dict[str, Season] = {
    "bega": Season(
        name="Bega",
        name_amharic="በጋ",
        months=(10, 11, 12, 1),
        description="Dry season (October-January). Clear skies, optimal for remote sensing.",
        thermal_regime="hot_dry",
    ),
    "belg": Season(
        name="Belg",
        name_amharic="በልግ",
        months=(2, 3, 4, 5),
        description="Small rains (February-May). Intermittent cloud cover.",
        thermal_regime="warm_transitional",
    ),
    "kiremt": Season(
        name="Kiremt",
        name_amharic="ክረምት",
        months=(6, 7, 8, 9),
        description="Main rainy season (June-September). Heavy cloud cover, limited optical RS.",
        thermal_regime="cool_wet",
    ),
}

# Sub-seasons for finer temporal analysis
SUB_SEASONS: Dict[str, Season] = {
    "bega_early": Season("Bega Early", "በጋ መጀመሪያ", (10, 11),
                         "Early dry season", "warm_dry"),
    "bega_peak": Season("Bega Peak", "በጋ ከፍተኛ", (12, 1),
                        "Peak dry season — hottest period", "hot_dry"),
    "belg_onset": Season("Belg Onset", "በልግ መጀመሪያ", (2, 3),
                         "Onset of small rains", "warm_transitional"),
    "belg_peak": Season("Belg Peak", "በልግ ከፍተኛ", (4, 5),
                        "Peak small rains", "warm_wet"),
    "kiremt_onset": Season("Kiremt Onset", "ክረምት መጀመሪያ", (6, 7),
                           "Onset of main rains", "cool_wet"),
    "kiremt_peak": Season("Kiremt Peak", "ክረምት ከፍተኛ", (8, 9),
                          "Peak rainy season — heaviest rainfall", "cool_wet"),
}


def get_season(month: int) -> str:
    """Return the Ethiopian season name for a Gregorian month."""
    for key, season in ETHIOPIAN_SEASONS.items():
        if month in season.months:
            return key
    return "bega"


def get_sub_season(month: int) -> str:
    """Return the sub-season name for a Gregorian month."""
    for key, sub in SUB_SEASONS.items():
        if month in sub.months:
            return key
    return "bega_early"


def season_date_range(season_key: str, year: int) -> Tuple[str, str]:
    """
    Return (start_date, end_date) strings for a season in a given Gregorian year.

    For seasons that cross the year boundary (e.g. Bega: Oct-Jan),
    the start is in `year` and the end in `year+1`.
    """
    season = ETHIOPIAN_SEASONS.get(season_key) or SUB_SEASONS.get(season_key)
    if season is None:
        raise ValueError(f"Unknown season: {season_key}")

    months = season.months
    first_month = months[0]
    last_month = months[-1]

    start_year = year
    end_year = year

    # Handle year-crossing seasons
    if last_month < first_month:
        end_year = year + 1

    start = f"{start_year}-{first_month:02d}-01"

    # End date is first day of month after last month
    if last_month == 12:
        end = f"{end_year + 1}-01-01"
    else:
        end = f"{end_year}-{last_month + 1:02d}-01"

    return start, end


def monthly_date_ranges(year: int) -> List[Dict[str, str]]:
    """Return list of {month, start, end, season, sub_season} for every month in a year."""
    ranges = []
    for m in range(1, 13):
        if m == 12:
            end = f"{year + 1}-01-01"
        else:
            end = f"{year}-{m + 1:02d}-01"

        ranges.append({
            "month": m,
            "month_name": datetime(year, m, 1).strftime("%B"),
            "start": f"{year}-{m:02d}-01",
            "end": end,
            "season": get_season(m),
            "season_name": ETHIOPIAN_SEASONS[get_season(m)].name,
            "sub_season": get_sub_season(m),
        })
    return ranges


# ---------------------------------------------------------------------------
# Gregorian ↔ Ethiopian conversion (simplified)
# ---------------------------------------------------------------------------

def gregorian_to_ethiopian(g_year: int, g_month: int, g_day: int) -> Tuple[int, int, int]:
    """
    Convert Gregorian date to Ethiopian calendar (approximate).

    The Ethiopian New Year (Meskerem 1) falls on September 11
    (or September 12 in Gregorian leap years preceding an Ethiopian leap year).
    """
    jdn = _gregorian_to_jdn(g_year, g_month, g_day)
    return _jdn_to_ethiopian(jdn)


def ethiopian_to_gregorian(e_year: int, e_month: int, e_day: int) -> Tuple[int, int, int]:
    """Convert Ethiopian date to Gregorian calendar."""
    jdn = _ethiopian_to_jdn(e_year, e_month, e_day)
    return _jdn_to_gregorian(jdn)


def _gregorian_to_jdn(year: int, month: int, day: int) -> int:
    """Gregorian date to Julian Day Number."""
    a = (14 - month) // 12
    y = year + 4800 - a
    m = month + 12 * a - 3
    return day + (153 * m + 2) // 5 + 365 * y + y // 4 - y // 100 + y // 400 - 32045


def _jdn_to_gregorian(jdn: int) -> Tuple[int, int, int]:
    """Julian Day Number to Gregorian date."""
    a = jdn + 32044
    b = (4 * a + 3) // 146097
    c = a - (146097 * b) // 4
    d = (4 * c + 3) // 1461
    e = c - (1461 * d) // 4
    m = (5 * e + 2) // 153
    day = e - (153 * m + 2) // 5 + 1
    month = m + 3 - 12 * (m // 10)
    year = 100 * b + d - 4800 + m // 10
    return year, month, day


def _ethiopian_to_jdn(year: int, month: int, day: int) -> int:
    """Ethiopian date to Julian Day Number."""
    return (1723856 + 365 * (year - 1) + year // 4 +
            30 * (month - 1) + day - 1)


def _jdn_to_ethiopian(jdn: int) -> Tuple[int, int, int]:
    """Julian Day Number to Ethiopian date."""
    r = (jdn - 1723856) % 1461
    n = r % 365 + 365 * (r // 1460)
    year = 4 * ((jdn - 1723856) // 1461) + r // 365 - r // 1460
    month = n // 30 + 1
    day = n % 30 + 1
    return year, month, day


def format_ethiopian_date(g_year: int, g_month: int, g_day: int) -> str:
    """Format a Gregorian date as an Ethiopian calendar string."""
    ey, em, ed = gregorian_to_ethiopian(g_year, g_month, g_day)
    month_name = ETHIOPIAN_MONTHS.get(em, f"Month {em}")
    return f"{month_name} {ed}, {ey} E.C."


def current_ethiopian_year() -> int:
    """Return the current Ethiopian year."""
    now = datetime.now()
    ey, _, _ = gregorian_to_ethiopian(now.year, now.month, now.day)
    return ey