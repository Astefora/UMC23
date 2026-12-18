"""Static figures for the reports.

Matplotlib is forced onto the Agg backend: these functions are called from the
CLI and from tests as well as from Jupyter, and the default interactive
backends fail without a display.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Optional

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

logger = logging.getLogger(__name__)

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10,
    }
)


def _save(fig, path: Optional[Path]) -> Optional[Path]:
    if path is None:
        return None
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    logger.info("figure saved: %s", path)
    return path


# --------------------------------------------------------------------------- #
def class_area_bars(areas: Dict[str, object], save_path: Optional[Path] = None) -> Optional[Path]:
    """Horizontal bars of area by LULC class."""
    table = areas["table"].sort_values("area_km2")
    fig, ax = plt.subplots(figsize=(8, max(3, 0.5 * len(table))))
    ax.barh(table["name"], table["area_km2"], color="#1f6feb")
    ax.set_xlabel("Area (km2)")
    ax.set_title(f"LULC class areas, {areas['year']}")
    for y, (area, pct) in enumerate(zip(table["area_km2"], table["percent"])):
        ax.text(area, y, f"  {area:,.1f} ({pct:.1f}%)", va="center", fontsize=9)
    ax.margins(x=0.18)
    return _save(fig, save_path)


def transition_heatmap(change: Dict[str, object], save_path: Optional[Path] = None) -> Optional[Path]:
    """Transition matrix with the diagonal (persistence) masked out.

    The diagonal is orders of magnitude larger than any transition, so plotting
    it makes every real change invisible.  It is reported separately.
    """
    table = change["table"].copy()
    matrix = table.values.astype(float)
    np.fill_diagonal(matrix, np.nan)

    labels = [str(c).split(" (")[0] for c in table.columns]
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    image = ax.imshow(matrix, cmap="YlOrRd")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel(f"to ({change['year_t2']})")
    ax.set_ylabel(f"from ({change['year_t1']})")
    ax.set_title("LULC transitions (km2), diagonal masked")
    fig.colorbar(image, ax=ax, label="km2")
    return _save(fig, save_path)


def trend_plot(frame: pd.DataFrame, result: Dict[str, object],
               save_path: Optional[Path] = None) -> Optional[Path]:
    """Observed series with the Theil-Sen line and the OLS line for comparison."""
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(frame["year"], frame["value"], "o-", color="#1f6feb", label="observed")

    x = np.array(result["x"], dtype=float)
    ts = result["theil_sen"]
    ax.plot(x, ts["slope"] * x + ts["intercept"], "--", color="#d1495b",
            label=f"Theil-Sen {ts['slope']:.4g}/yr")
    ols = result["ols"]
    ax.plot(x, ols["slope"] * x + ols["intercept"], ":", color="#7a8899",
            label=f"OLS {ols['slope']:.4g}/yr")

    ax.set_xlabel("Year")
    ax.set_ylabel(result["label"])
    ax.set_title(f"{result['label']}: {'significant' if result['significant'] else 'no significant'} trend")
    ax.legend(fontsize=9)
    return _save(fig, save_path)


def time_series_grid(frames: Dict[str, pd.DataFrame], save_path: Optional[Path] = None) -> Optional[Path]:
    """One panel per variable."""
    n = max(len(frames), 1)
    cols = 2
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(11, 3.2 * rows), squeeze=False)
    for ax, (name, frame) in zip(axes.ravel(), frames.items()):
        ax.plot(frame["year"], frame["value"], "o-", color="#1f6feb")
        ax.set_title(name, fontsize=11)
        ax.set_xlabel("Year")
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    fig.tight_layout()
    return _save(fig, save_path)


def sensitivity_bars(sensitivity: pd.DataFrame, save_path: Optional[Path] = None) -> Optional[Path]:
    """Mean pressure index under each weighting scheme."""
    frame = sensitivity.sort_values("mean")
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(frame) + 2))
    ax.barh(frame["scheme"], frame["mean"], color="#3f6f9f")
    ax.set_xlabel("Mean pressure index")
    ax.set_title("Sensitivity of the index to the weighting scheme")
    return _save(fig, save_path)


def urban_expansion_bars(expansion: Dict[str, object], save_path: Optional[Path] = None) -> Optional[Path]:
    """Stacked built-up composition at both dates."""
    fig, ax = plt.subplots(figsize=(7, 4))
    years = [expansion["year_t1"], expansion["year_t2"]]
    persistent = [expansion["persistent_km2"], expansion["persistent_km2"]]
    extra = [expansion["loss_km2"], expansion["new_km2"]]
    ax.bar(years, persistent, color="#1f6feb", label="persistent")
    ax.bar(years, extra, bottom=persistent, color="#d1495b", label="lost / new")
    ax.set_ylabel("Built-up area (km2)")
    ax.set_title(
        f"Built-up area {expansion['year_t1']}-{expansion['year_t2']} "
        f"({expansion['net_change_km2']:+,.2f} km2)"
    )
    ax.legend()
    return _save(fig, save_path)
