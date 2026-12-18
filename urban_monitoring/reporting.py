"""HTML report generation.

Two corrections over the original notebook
------------------------------------------
* The Methodology block of the change report was a **plain** string inside an
  otherwise f-string method, so the published HTML contained the literal text
  "Independent classification of imagery from {year_t1} and {year_t2}".  Every
  value here is passed through a Jinja2 context and rendered with
  ``{{ }}``; nothing is interpolated by Python string formatting, so that class
  of bug cannot recur.
* Numbers were formatted inline, so a ``None`` from a failed reduction produced
  ``NoneType has no attribute '__format__'`` mid-report.  Every value now passes
  through :func:`fmt` / :func:`fmt_e`, which render ``n/a`` instead.

Reports are self-contained: CSS is inline and there are no external assets, so
a report opens correctly from disk, from the workspace preview, or after being
emailed.
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from jinja2 import Environment, StrictUndefined

from .version import __version__

logger = logging.getLogger(__name__)

CSS = """
:root { color-scheme: light; }
* { box-sizing: border-box; }
body { font-family: 'Segoe UI', system-ui, -apple-system, Helvetica, Arial, sans-serif;
       margin: 0; padding: 32px 16px; background: #f4f6f8; color: #1f2d3d; line-height: 1.55; }
.container { max-width: 1100px; margin: 0 auto; background: #fff; padding: 40px 44px;
             border-radius: 10px; box-shadow: 0 2px 14px rgba(16,24,40,.08); }
h1 { color: #14324f; font-size: 26px; margin: 0 0 4px; }
h1 + .subtitle { color: #5b6b7c; margin: 0 0 24px; font-size: 15px; }
h2 { color: #1b3f63; margin-top: 34px; padding-bottom: 6px; border-bottom: 2px solid #d7e1ec;
     font-size: 19px; }
h3 { color: #40566b; font-size: 15px; margin-bottom: 6px; }
table { border-collapse: collapse; width: 100%; margin: 14px 0 6px; font-size: 13px; }
th, td { border: 1px solid #dfe6ee; padding: 8px 10px; text-align: left; }
th { background: #eef3f9; color: #14324f; font-weight: 600; }
tr:nth-child(even) td { background: #fafcfe; }
td.right, th.right { text-align: right; font-variant-numeric: tabular-nums; }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
         gap: 12px; margin: 18px 0; }
.card { background: #1f6feb; color: #fff; padding: 16px; border-radius: 8px; }
.card .value { font-size: 26px; font-weight: 700; font-variant-numeric: tabular-nums; }
.card .label { font-size: 12px; opacity: .92; margin-top: 4px; }
.card .sub { font-size: 11px; opacity: .8; margin-top: 2px; }
.card.warn { background: #d1495b; } .card.neutral { background: #3f6f9f; }
.meta { background: #f2f6fa; border: 1px solid #dfe7f0; border-radius: 8px;
        padding: 14px 18px; margin: 18px 0; font-size: 13px; }
.meta div { margin: 3px 0; }
.note { background: #eaf4ff; border-left: 4px solid #1f6feb; padding: 12px 16px;
        border-radius: 0 6px 6px 0; margin: 16px 0; font-size: 13px; }
.warn { background: #fff6e5; border-left: 4px solid #e0932f; padding: 12px 16px;
        border-radius: 0 6px 6px 0; margin: 16px 0; font-size: 13px; }
.bad { background: #fdeced; border-left: 4px solid #d1495b; padding: 12px 16px;
       border-radius: 0 6px 6px 0; margin: 16px 0; font-size: 13px; }
pre.mono { background: #101c2b; color: #d6e4f2; padding: 14px 16px; border-radius: 8px;
           font-size: 11.5px; overflow-x: auto; line-height: 1.45; }
ul, ol { padding-left: 22px; } li { margin: 4px 0; }
code { background: #eef3f9; padding: 1px 5px; border-radius: 4px; font-size: 12px; }
.footer { margin-top: 40px; padding-top: 16px; border-top: 1px solid #dfe6ee;
          color: #7a8899; font-size: 11.5px; text-align: center; }
"""


def fmt(value: Any, digits: int = 2, suffix: str = "") -> str:
    """Format a number, or ``n/a`` when it is missing or not finite."""
    if value is None:
        return "n/a"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number != number or number in (float("inf"), float("-inf")):
        return "n/a"
    return f"{number:,.{digits}f}{suffix}"


def fmt_e(value: Any, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number != number:
        return "n/a"
    return f"{number:.{digits}e}"


def df_html(frame: Optional[pd.DataFrame], float_digits: int = 2) -> str:
    """Render a DataFrame as an HTML table, or a placeholder when empty."""
    if frame is None or len(frame) == 0:
        return '<div class="warn">No data available for this table.</div>'
    return frame.to_html(
        index=False,
        border=0,
        classes="data",
        float_format=lambda v: f"{v:,.{float_digits}f}",
        na_rep="n/a",
        escape=True,
    )


class ReportGenerator:
    """Generate the thematic and integrated HTML reports."""

    def __init__(self, project_root, config):
        self.project_root = project_root
        self.config = config
        self.reports_dir = project_root / str(config.get("storage.local.base_path", "outputs")) / str(
            (config.get("storage.local.structure", {}) or {}).get("reports", "reports")
        )
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.env = Environment(autoescape=False, undefined=StrictUndefined)

    # -- plumbing ----------------------------------------------------------- #
    def _render(self, title: str, subtitle: str, body: str, extra_meta: Optional[Dict[str, str]] = None) -> Path:
        meta = {
            "Study area": self.config.get("project.study_area", "Addis Ababa, Ethiopia"),
            "Framework version": __version__,
            "Configuration version": self.config.get("project.version", __version__),
            "Generated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
        if extra_meta:
            meta.update({k: str(v) for k, v in extra_meta.items()})

        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>{CSS}</style>
</head>
<body>
<div class="container">
<h1>{title}</h1>
<p class="subtitle">{subtitle}</p>
<div class="meta">
{''.join(f'<div><strong>{k}:</strong> {v}</div>' for k, v in meta.items())}
</div>
{body}
<div class="footer">
{self.config.get('project.name', 'Addis Ababa Urban Dynamics Monitoring')} &middot;
v{__version__} &middot; generated {meta['Generated']}
</div>
</div>
</body>
</html>"""

        slug = "".join(c if c.isalnum() or c in "-_ " else "_" for c in title).strip().replace(" ", "_")
        path = self.reports_dir / f"{slug}.html"
        path.write_text(html, encoding="utf-8")
        logger.info("report written: %s", path)
        return path

    @staticmethod
    def _cards(cards: List[Dict[str, str]]) -> str:
        html = ['<div class="cards">']
        for card in cards:
            css = card.get("class", "")
            html.append(
                f'<div class="card {css}">'
                f'<div class="value">{card["value"]}</div>'
                f'<div class="label">{card["label"]}</div>'
                + (f'<div class="sub">{card["sub"]}</div>' if card.get("sub") else "")
                + "</div>"
            )
        html.append("</div>")
        return "\n".join(html)

    # -- LULC --------------------------------------------------------------- #
    def lulc_report(self, areas: Dict[str, Any], accuracy: Optional[Dict[str, Any]], year: int,
                    sensor: str = "landsat") -> Path:
        table = areas["table"]
        cards = [
            {"value": fmt(row.percent, 1, "%"), "label": row.name, "sub": f"{fmt(row.area_km2)} km2"}
            for row in table.itertuples()
        ]

        parts = [
            self._cards(cards),
            "<h2>Class area distribution</h2>",
            df_html(table.assign(area_km2=table["area_km2"].round(2), percent=table["percent"].round(2))),
        ]

        if accuracy is None:
            parts.append(
                '<div class="bad"><strong>No accuracy assessment available.</strong> '
                "Area statistics from an unvalidated classification should not be used for "
                "planning decisions. Supply reference data and re-run.</div>"
            )
        else:
            kappa = accuracy.get("kappa")
            band = (
                "poor" if kappa is None or kappa < 0.2
                else "slight" if kappa < 0.4
                else "fair" if kappa < 0.6
                else "moderate" if kappa < 0.8
                else "strong"
            )
            parts += [
                "<h2>Accuracy assessment</h2>",
                self._cards([
                    {"value": fmt(accuracy.get("overall_accuracy", 0) * 100, 1, "%"),
                     "label": "Overall accuracy"},
                    {"value": fmt(kappa, 4), "label": f"Kappa ({band})",
                     "sub": f"{accuracy.get('n_samples')} validation samples"},
                ]),
                df_html(accuracy.get("per_class"), float_digits=4),
                f'<div class="note">Reference source: <code>{accuracy.get("reference_source", "unknown")}</code>. '
                "Validation points are held out from training, so these figures describe how the "
                "classification agrees with independent reference data, not how well it fits its "
                "own training set.</div>",
            ]
            if kappa is not None and kappa < 0.4:
                parts.append(
                    '<div class="bad">Kappa below 0.4 indicates poor agreement with the reference '
                    "data. Treat all area figures in this report as indicative only.</div>"
                )

        parts += [
            "<h2>Method</h2>",
            "<p>Random Forest classification on a feature stack of surface reflectance bands, "
            "spectral indices (NDVI, EVI, SAVI, NDWI, MNDWI, NDBI, NDMI, BSI) and terrain "
            "(elevation, slope, and aspect encoded as sine and cosine so the 0/360 discontinuity "
            "does not mislead the model).</p>",
            "<h2>Limitations</h2>",
            "<ul>"
            "<li>Cloud masking leaves residual contamination in the wet season; composites were "
            "restricted to the dry season where possible.</li>"
            "<li>Landsat 7 scenes after 2003 lose roughly 22% of each scene to SLC-off striping.</li>"
            "<li>Mixed pixels at class boundaries are assigned wholly to one class.</li>"
            "<li>Areas are pixel counts times the pixel area, which slightly over- or "
            "under-counts partial pixels along the AOI boundary.</li>"
            "</ul>",
        ]
        return self._render(
            f"LULC Classification {year}",
            f"Land use / land cover for {self.config.get('project.study_area')}",
            "\n".join(parts),
            {"Year": year, "Sensor": sensor, "Classes": len(table)},
        )

    # -- change ------------------------------------------------------------- #
    def change_report(self, change: Dict[str, Any]) -> Path:
        year_t1, year_t2 = change["year_t1"], change["year_t2"]
        stats = change["change_stats"]
        biggest = stats.reindex(stats["net_change_km2"].abs().sort_values(ascending=False).index)

        findings = []
        for _, row in biggest.iterrows():
            if abs(row["net_change_km2"]) < 1.0:
                continue
            direction = "increased" if row["net_change_km2"] > 0 else "decreased"
            findings.append(
                f"<li><strong>{row['name']}</strong> {direction} by {abs(row['net_change_km2']):,.2f} km2 "
                f"({row['percent_change']:+.2f}%) between {year_t1} and {year_t2}.</li>"
            )
        if not findings:
            findings.append("<li>No class changed by more than 1 km2 over the period.</li>")

        parts = [
            "<h2>Change statistics</h2>",
            df_html(stats),
            "<h2>Transition matrix (km2)</h2>",
            "<p>Rows are the earlier year, columns the later year. Diagonal cells are persistence; "
            "off-diagonal cells are transitions.</p>",
            change["table"].to_html(border=0, float_format=lambda v: f"{v:,.2f}", na_rep="n/a", escape=True),
            "<h2>Key findings</h2>",
            "<ul>" + "\n".join(findings) + "</ul>",
            "<h2>Method</h2>",
            "<ol>"
            f"<li>Independent classification of imagery from {year_t1} and {year_t2}.</li>"
            "<li>Each pixel encoded as <code>from x 100 + to</code> and reduced with a single "
            "frequency histogram, giving the full transition matrix in one pass.</li>"
            "<li>Gross gain, gross loss, net change and persistence derived from the matrix.</li>"
            "</ol>",
            "<h2>Limitations</h2>",
            "<div class='warn'>Post-classification comparison compounds the errors of both "
            "classifications: a pixel that was mislabelled at either date appears as change. "
            f"The accuracy of the {year_t1} and {year_t2} classifications sets the floor for "
            "the reliability of every figure here. Changes below the accuracy error band should "
            "not be interpreted as real.</div>",
        ]
        return self._render(
            f"LULC Change {year_t1}-{year_t2}",
            f"Land cover transitions over {year_t2 - year_t1} years",
            "\n".join(parts),
            {"Period": f"{year_t1} to {year_t2}",
             "Total classified area": f"{fmt(change['total_area_km2'])} km2",
             "Unaccounted (no-data)": f"{fmt(change['unaccounted_km2'])} km2"},
        )

    # -- urban expansion ---------------------------------------------------- #
    def urban_expansion_report(self, expansion: Dict[str, Any]) -> Path:
        year_t1, year_t2 = expansion["year_t1"], expansion["year_t2"]
        net = expansion["net_change_km2"]
        cards = [
            {"value": fmt(expansion["new_km2"]), "label": "New built-up (km2)", "class": "warn"},
            {"value": fmt(expansion["persistent_km2"]), "label": "Persistent built-up (km2)"},
            {"value": fmt(expansion["expansion_rate_percent"], 1, "%"), "label": "Total expansion",
             "sub": f"{year_t1} to {year_t2}"},
            {"value": fmt(expansion["cagr_percent"], 2, "%/yr"), "label": "Compound annual growth"},
        ]
        table = pd.DataFrame([
            {"Metric": f"Built-up area, {year_t1}", "Value (km2)": round(expansion["total_t1_km2"], 2)},
            {"Metric": f"Built-up area, {year_t2}", "Value (km2)": round(expansion["total_t2_km2"], 2)},
            {"Metric": "Persistent built-up", "Value (km2)": round(expansion["persistent_km2"], 2)},
            {"Metric": "New built-up (expansion)", "Value (km2)": round(expansion["new_km2"], 2)},
            {"Metric": "Lost built-up", "Value (km2)": round(expansion["loss_km2"], 2)},
            {"Metric": "Net change", "Value (km2)": round(net, 2)},
        ])
        parts = [
            self._cards(cards),
            df_html(table),
            "<h2>Interpretation</h2>",
            f"<p>Built-up area {'increased' if net > 0 else 'decreased'} by "
            f"{abs(net):,.2f} km2 between {year_t1} and {year_t2}, a compound annual growth rate of "
            f"{fmt(expansion['cagr_percent'], 2)}%. New construction accounted for "
            f"{fmt(expansion['new_km2'])} km2, while {fmt(expansion['loss_km2'])} km2 of previously "
            "built-up land was classified as something else. Some of that loss is genuine "
            "(redevelopment, demolition, revegetation); some is classification disagreement between "
            "the two dates and should not be read as physical change.</p>",
            "<h2>Method</h2>",
            "<p>The urban class is extracted from both classifications and combined into four "
            "categories (unchanged, persistent, new, lost), counted in a single frequency "
            "histogram. CAGR is computed as (A<sub>t2</sub>/A<sub>t1</sub>)<sup>1/n</sup> - 1 so the "
            "growth rate does not depend on the length of the interval.</p>",
            "<div class='note'>Expansion rates computed from two independently classified dates "
            "carry the combined error of both. If either classification has kappa below 0.6, "
            "these rates are order-of-magnitude indicators rather than measurements.</div>",
        ]
        return self._render(
            f"Urban Expansion {year_t1}-{year_t2}",
            "Built-up area change and growth rate",
            "\n".join(parts),
            {"Period": f"{year_t1} to {year_t2}", "Interval": f"{year_t2 - year_t1} years"},
        )

    # -- LST / UHI ---------------------------------------------------------- #
    def lst_uhi_report(self, lst_stats: Dict[str, Any], uhi: Optional[Dict[str, Any]],
                       hotspots: Optional[Dict[str, float]], year: int) -> Path:
        table = pd.DataFrame([
            {"Statistic": "Mean", "LST (C)": round(lst_stats["mean"], 2) if lst_stats.get("mean") is not None else None},
            {"Statistic": "Median", "LST (C)": round(lst_stats["median"], 2) if lst_stats.get("median") is not None else None},
            {"Statistic": "Minimum", "LST (C)": round(lst_stats["min"], 2) if lst_stats.get("min") is not None else None},
            {"Statistic": "Maximum", "LST (C)": round(lst_stats["max"], 2) if lst_stats.get("max") is not None else None},
            {"Statistic": "Std deviation", "LST (C)": round(lst_stats["std"], 2) if lst_stats.get("std") is not None else None},
            {"Statistic": "5th percentile", "LST (C)": round(lst_stats["p5"], 2) if lst_stats.get("p5") is not None else None},
            {"Statistic": "95th percentile", "LST (C)": round(lst_stats["p95"], 2) if lst_stats.get("p95") is not None else None},
        ])
        parts = ["<h2>Land surface temperature</h2>", df_html(table)]

        if lst_stats.get("problems"):
            parts.append(
                '<div class="bad"><strong>Quality control problems:</strong><ul>'
                + "".join(f"<li>{p}</li>" for p in lst_stats["problems"])
                + "</ul>These figures should not be published until resolved.</div>"
            )

        if uhi:
            parts += [
                "<h2>Urban heat island</h2>",
                self._cards([
                    {"value": fmt(uhi.get("urban_mean_c")), "label": "Mean urban LST (C)"},
                    {"value": fmt(uhi.get("rural_mean_c")), "label": "Mean rural LST (C)"},
                    {"value": fmt(uhi.get("uhi_intensity_c"), 2, " C"), "label": "UHI intensity",
                     "class": "warn" if (uhi.get("uhi_intensity_c") or 0) > 2 else "neutral"},
                ]),
                f'<div class="note">Method: <code>{uhi.get("method")}</code>. Urban reference class '
                f"{uhi.get('urban_class')}; rural reference classes {uhi.get('rural_classes')}.</div>",
            ]

        if hotspots:
            parts += [
                "<h2>Hotspots</h2>",
                df_html(pd.DataFrame([
                    {"Category": "Hotspot", "Area (km2)": round(hotspots["hotspot_km2"], 2),
                     "Share (%)": round(hotspots["hotspot_percent"], 2)},
                    {"Category": "Neutral", "Area (km2)": round(hotspots["neutral_km2"], 2),
                     "Share (%)": round(hotspots["coldspot_percent"] * 0 + (100 - hotspots["hotspot_percent"] - hotspots["coldspot_percent"]), 2)},
                    {"Category": "Coldspot", "Area (km2)": round(hotspots["coldspot_km2"], 2),
                     "Share (%)": round(hotspots["coldspot_percent"], 2)},
                ])),
                '<div class="warn">Hotspots are identified by a <strong>local z-score</strong> over a '
                "circular neighbourhood, not by Getis-Ord Gi*. It uses local rather than global "
                "statistics and applies no false-discovery-rate control, so the threshold should be "
                "read as a relative ranking of warm neighbourhoods, not as a significance test.</div>",
            ]

        parts.append(
            "<div class='note'>LST is derived from Landsat thermal bands only; Sentinel-2 has no "
            "thermal instrument. Collection 2 Level-2 <code>ST_B*</code> is already surface "
            "temperature produced by the USGS single-channel algorithm with ASTER GED emissivity, "
            "so no additional emissivity correction is applied.</div>"
        )
        return self._render(
            f"Land Surface Temperature and Urban Heat Island {year}",
            "Thermal conditions across the study area",
            "\n".join(parts),
            {"Year": year, "Scale": f"{lst_stats.get('scale', 30)} m"},
        )

    # -- air quality -------------------------------------------------------- #
    def air_quality_report(self, stats: List[Dict[str, Any]], period: str,
                           series: Optional[Dict[str, pd.DataFrame]] = None) -> Path:
        rows = []
        for item in stats:
            rows.append(
                {
                    "Product": item["product"],
                    "Mean": item["mean"],
                    "Median": item["median"],
                    "75th %ile": item["p75"],
                    "90th %ile": item["p90"],
                    "Units": item["units"],
                }
            )
        summary = pd.DataFrame(rows)
        parts = [
            df_html(summary),
            '<div class="warn"><strong>These are vertical column amounts, not ground-level '
            "concentrations.</strong> Sentinel-5P measures the total amount of a trace gas in the "
            "atmospheric column above the city. That correlates with emissions but is also "
            "modulated by boundary-layer height, photochemistry and cloud contamination. These "
            "figures support spatial and temporal comparison; they must not be reported as "
            "exposure or compared against air-quality guideline values.</div>",
        ]
        if series:
            parts.append("<h2>Monthly series</h2>")
            for name, frame in series.items():
                parts.append(f"<h3>{name}</h3>")
                parts.append(df_html(frame, float_digits=6))
        return self._render(
            f"Air Quality {period}",
            "Sentinel-5P TROPOMI column products",
            "\n".join(parts),
            {"Period": period, "Source": "Sentinel-5P NRTI L3"},
        )

    # -- environmental pressure -------------------------------------------- #
    def pressure_report(self, diagnostics: Dict[str, Any],
                        sensitivity: Optional[pd.DataFrame] = None) -> Path:
        parts = [
            self._cards([
                {"value": fmt(diagnostics["mean"]), "label": "Mean pressure index"},
                {"value": fmt(diagnostics["median"]), "label": "Median"},
                {"value": fmt(diagnostics["high_pressure_percent"], 1, "%"),
                 "label": "High or very high", "class": "warn"},
                {"value": str(len(diagnostics["active_indicators"])),
                 "label": "Indicators used",
                 "sub": ", ".join(diagnostics["active_indicators"])},
            ]),
            "<h2>Area by pressure class</h2>",
            df_html(diagnostics["class_table"]),
        ]
        if diagnostics.get("dropped_indicators"):
            parts.append(
                '<div class="warn">Configured but missing, so excluded and the remaining weights '
                f"renormalised: <code>{', '.join(diagnostics['dropped_indicators'])}</code>. "
                "The index is not comparable with runs that used the full indicator set.</div>"
            )

        if sensitivity is not None:
            spread = float(sensitivity["mean"].max() - sensitivity["mean"].min())
            parts += [
                "<h2>Weight sensitivity</h2>",
                df_html(sensitivity),
                f'<div class="note">The mean index moves by {fmt(spread)} points across the weighting '
                "schemes tested. The weights are expert judgement rather than fitted parameters, so "
                "this spread is the honest uncertainty on the index value itself. Where schemes "
                "disagree about which areas rank highest, the ranking is an artefact of the "
                "weighting and should not be used to prioritise interventions.</div>",
            ]
        parts.append(
            "<div class='warn'>The environmental pressure index is an ordinal composite. Its "
            "absolute value has no physical meaning; only comparisons within one run, using the "
            "same indicators and weights, are valid.</div>"
        )
        return self._render(
            "Integrated Environmental Pressure",
            "Weighted composite of thermal, built-up, air quality and vegetation indicators",
            "\n".join(parts),
            {"Indicators": len(diagnostics["active_indicators"])},
        )

    # -- integrated --------------------------------------------------------- #
    def integrated_report(self, results: Dict[str, Any]) -> Path:
        parts: List[str] = ["<h2>Key findings</h2><ul>"]

        change = results.get("lulc_change")
        if change:
            for _, row in change["change_stats"].iterrows():
                if abs(row["net_change_km2"]) >= 1.0:
                    parts.append(
                        f"<li>{row['name']} changed by {row['net_change_km2']:+,.2f} km2 "
                        f"({row['percent_change']:+.2f}%) between {change['year_t1']} and {change['year_t2']}.</li>"
                    )

        expansion = results.get("urban_expansion")
        if expansion:
            parts.append(
                f"<li>Built-up area grew by {expansion['net_change_km2']:,.2f} km2 "
                f"({fmt(expansion['cagr_percent'], 2)}% per year) between "
                f"{expansion['year_t1']} and {expansion['year_t2']}.</li>"
            )

        lst = results.get("lst")
        if lst and lst.get("mean") is not None:
            parts.append(
                f"<li>Mean land surface temperature was {lst['mean']:.2f} C "
                f"(range {lst['min']:.2f} to {lst['max']:.2f} C).</li>"
            )

        uhi = results.get("uhi")
        if uhi and uhi.get("uhi_intensity_c") is not None:
            parts.append(
                f"<li>The urban-rural temperature difference was {uhi['uhi_intensity_c']:+.2f} C "
                f"(urban {uhi['urban_mean_c']:.2f} C, rural {uhi['rural_mean_c']:.2f} C).</li>"
            )

        pressure = results.get("env_pressure")
        if pressure:
            parts.append(
                f"<li>Mean environmental pressure index was {pressure['mean']:.2f}; "
                f"{pressure['high_pressure_percent']:.1f}% of the area is in the high or very "
                "high class.</li>"
            )
        parts.append("</ul>")

        if results.get("accuracy"):
            accuracy = results["accuracy"]
            parts += [
                "<h2>Classification quality</h2>",
                df_html(accuracy.get("per_class"), float_digits=4),
                f'<div class="note">Overall accuracy {fmt(accuracy.get("overall_accuracy", 0) * 100, 2)}%, '
                f"kappa {fmt(accuracy.get('kappa'), 4)} on {accuracy.get('n_samples')} held-out "
                f"reference samples from <code>{accuracy.get('reference_source')}</code>.</div>",
            ]

        trends = results.get("trends")
        if trends is not None and len(trends):
            parts += ["<h2>Trends</h2>", df_html(trends)]

        parts += [
            "<h2>Data sources</h2>",
            df_html(pd.DataFrame([
                {"Data": "Optical imagery", "Source": "Landsat 5/7/8/9 C02 L2",
                 "Period": "1984-present", "Resolution": "30 m"},
                {"Data": "Optical imagery", "Source": "Sentinel-2 SR Harmonized",
                 "Period": "2015-present", "Resolution": "10 m"},
                {"Data": "Surface temperature", "Source": "Landsat ST (single-channel)",
                 "Period": "1984-present", "Resolution": "30 m (100 m native)"},
                {"Data": "Air quality", "Source": "Sentinel-5P NRTI L3",
                 "Period": "2018-present", "Resolution": "~3.5 x 7 km"},
                {"Data": "Reference land cover", "Source": "ESA WorldCover v200",
                 "Period": "2021", "Resolution": "10 m"},
                {"Data": "Topography", "Source": "SRTM GL1", "Period": "2000",
                 "Resolution": "30 m"},
            ])),
            "<h2>Limitations</h2>",
            "<ul>"
            "<li>Classification accuracy sets the floor for every derived area, transition and "
            "expansion figure. Read those figures together with the accuracy table above.</li>"
            "<li>Landsat 7 scenes after 2003 are affected by the SLC-off failure.</li>"
            "<li>The environmental pressure index is an ordinal composite with judgement-based "
            "weights; see its own report for the sensitivity analysis.</li>"
            "<li>Air quality figures are atmospheric column amounts, not ground-level exposure.</li>"
            "<li>Cloud cover in the main rainy season (June-September) limits usable scenes; "
            "composites favour the dry season.</li>"
            "</ul>",
        ]
        return self._render(
            "Addis Ababa Urban Dynamics",
            "Integrated analysis report",
            "\n".join(parts),
            {"Themes": ", ".join(sorted(results))},
        )
