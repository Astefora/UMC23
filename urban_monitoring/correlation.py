"""
urban_monitoring.correlation
==============================

Cross-metric spatial and temporal correlation analysis.

Analyses the relationships between:
- NDVI and LST (urban cooling effect)
- NDBI and LST (built-up heating)
- ISA and UHI (impervious surface heat island)
- NDVI and NDBI (vegetation-urban trade-off)
- Air quality and built-up density
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Tuple

import ee

LOG = logging.getLogger(__name__)


class CorrelationAnalyzer:
    """
    Spatial and temporal correlation between environmental metrics.

    Parameters
    ----------
    aoi : ee.Geometry or ee.FeatureCollection
    config : Configuration
    """

    def __init__(self, aoi: Any, config: Any) -> None:
        self.aoi = aoi
        self.config = config
        self._scale = config.get("processing.scale", 30) if config else 30

    # ----- Spatial correlation (single year) --------------------------------

    def spatial_correlation(
        self,
        image_a: ee.Image,
        image_b: ee.Image,
        label_a: str = "A",
        label_b: str = "B",
        n_samples: int = 5000,
        scale: Optional[int] = None,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """
        Pearson correlation between two single-band images (sampled).

        Returns dict with r, r_squared, p_value, n, slope, intercept.
        """
        scale = scale or self._scale

        # Stack bands
        combined = image_a.select(0).rename("band_a").addBands(
            image_b.select(0).rename("band_b")
        )

        # Sample
        samples = combined.sample(
            region=self.aoi, scale=scale,
            numPixels=n_samples, seed=seed,
            geometries=False,
        )

        n = samples.size().getInfo()
        if n < 10:
            return {"error": "Too few valid samples", "n": n,
                    "label_a": label_a, "label_b": label_b}

        # Pearson r via reduceColumns
        corr = samples.reduceColumns(
            reducer=ee.Reducer.pearsonsCorrelation(),
            selectors=["band_a", "band_b"],
        ).getInfo()

        r = corr.get("correlation", 0) or 0
        p = corr.get("p-value", 1) or 1

        # Linear regression
        lr = samples.reduceColumns(
            reducer=ee.Reducer.linearRegression(
                numX=1, numY=1
            ),
            selectors=["band_a", "band_b"],
        ).getInfo()

        # Extract slope/intercept from matrix
        coeffs = lr.get("coefficients", [[0], [0]]) if lr else [[0], [0]]
        slope = coeffs[0][0] if isinstance(coeffs[0], list) else coeffs[0]
        intercept = coeffs[1][0] if len(coeffs) > 1 and isinstance(coeffs[1], list) else 0

        result = {
            "label_a": label_a,
            "label_b": label_b,
            "r": float(r),
            "r_squared": float(r ** 2),
            "p_value": float(p),
            "n_samples": n,
            "slope": float(slope),
            "intercept": float(intercept),
            "significance": "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns",
            "relationship": (
                "strong positive" if r > 0.7 else
                "moderate positive" if r > 0.4 else
                "weak positive" if r > 0.1 else
                "negligible" if abs(r) <= 0.1 else
                "weak negative" if r > -0.4 else
                "moderate negative" if r > -0.7 else
                "strong negative"
            ),
        }

        LOG.info("Correlation %s vs %s: r=%.3f, p=%.4f (%s), n=%d",
                 label_a, label_b, r, p, result["significance"], n)
        return result

    def correlation_matrix(
        self,
        images: Dict[str, ee.Image],
        n_samples: int = 5000,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """
        Pairwise correlation matrix for multiple indicators.

        Parameters
        ----------
        images : {name: ee.Image}
            Single-band images.

        Returns
        -------
        dict with 'matrix', 'pairs', 'labels'
        """
        labels = sorted(images.keys())
        n = len(labels)
        matrix = [[0.0] * n for _ in range(n)]
        pairs = []

        for i in range(n):
            matrix[i][i] = 1.0  # diagonal
            for j in range(i + 1, n):
                result = self.spatial_correlation(
                    images[labels[i]], images[labels[j]],
                    labels[i], labels[j],
                    n_samples=n_samples, seed=seed,
                )
                r = result.get("r", 0)
                matrix[i][j] = r
                matrix[j][i] = r
                pairs.append(result)

        return {
            "labels": labels,
            "matrix": matrix,
            "pairs": pairs,
            "n_indicators": n,
        }

    # ----- Temporal correlation (across years) ------------------------------

    def temporal_correlation(
        self,
        yearly_a: Dict[int, float],
        yearly_b: Dict[int, float],
        label_a: str = "A",
        label_b: str = "B",
    ) -> Dict[str, Any]:
        """
        Temporal Pearson correlation between two annual time series.

        Parameters
        ----------
        yearly_a, yearly_b : {year: mean_value}
        """
        common_years = sorted(set(yearly_a) & set(yearly_b))
        if len(common_years) < 3:
            return {"error": "Need >= 3 common years", "n_years": len(common_years)}

        a = [yearly_a[y] for y in common_years]
        b = [yearly_b[y] for y in common_years]
        n = len(common_years)

        mean_a = sum(a) / n
        mean_b = sum(b) / n

        cov = sum((a[i] - mean_a) * (b[i] - mean_b) for i in range(n)) / n
        std_a = math.sqrt(sum((x - mean_a) ** 2 for x in a) / n)
        std_b = math.sqrt(sum((x - mean_b) ** 2 for x in b) / n)

        if std_a < 1e-12 or std_b < 1e-12:
            r = 0.0
        else:
            r = cov / (std_a * std_b)

        # t-test for significance
        if abs(r) >= 1.0:
            t_stat = float("inf")
            p_value = 0.0
        else:
            t_stat = r * math.sqrt((n - 2) / (1 - r ** 2))
            # Approximate p-value using normal distribution for large n
            p_value = 2 * (1 - _norm_cdf(abs(t_stat)))

        return {
            "label_a": label_a, "label_b": label_b,
            "years": common_years,
            "values_a": a, "values_b": b,
            "r": r, "r_squared": r ** 2,
            "p_value": p_value, "n_years": n,
            "significance": "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else "ns",
        }

    # ----- Standard urban analysis pairs -----------------------------------

    def urban_correlations(
        self,
        ndvi: ee.Image,
        ndbi: ee.Image,
        lst: Optional[ee.Image] = None,
        uhi: Optional[ee.Image] = None,
        isa: Optional[ee.Image] = None,
        air_quality: Optional[ee.Image] = None,
        n_samples: int = 5000,
    ) -> List[Dict[str, Any]]:
        """
        Compute standard urban analysis correlation pairs.

        Returns list of correlation result dicts.
        """
        results = []

        # Always available
        results.append(self.spatial_correlation(
            ndvi, ndbi, "NDVI", "NDBI", n_samples))

        if lst is not None:
            results.append(self.spatial_correlation(
                ndvi, lst, "NDVI", "LST", n_samples))
            results.append(self.spatial_correlation(
                ndbi, lst, "NDBI", "LST", n_samples))

        if uhi is not None:
            results.append(self.spatial_correlation(
                ndvi, uhi, "NDVI", "UHI", n_samples))
            results.append(self.spatial_correlation(
                ndbi, uhi, "NDBI", "UHI", n_samples))

        if isa is not None:
            if lst is not None:
                results.append(self.spatial_correlation(
                    isa, lst, "ISA", "LST", n_samples))
            if uhi is not None:
                results.append(self.spatial_correlation(
                    isa, uhi, "ISA", "UHI", n_samples))

        if air_quality is not None and ndbi is not None:
            results.append(self.spatial_correlation(
                ndbi, air_quality, "NDBI", "AirQuality", n_samples))

        return results

    def format_correlations(self, results: List[Dict[str, Any]]) -> str:
        """Format correlation results as aligned text."""
        lines = [
            f"{'Pair':<25} {'r':>7} {'r²':>7} {'p':>8} {'Sig':>5} {'Relationship':<20}",
            "-" * 75,
        ]
        for r in results:
            if "error" in r:
                lines.append(f"{r['label_a']} vs {r['label_b']}: {r['error']}")
                continue
            pair = f"{r['label_a']} vs {r['label_b']}"
            lines.append(
                f"{pair:<25} {r['r']:>7.3f} {r['r_squared']:>7.3f} "
                f"{r['p_value']:>8.4f} {r['significance']:>5} "
                f"{r['relationship']:<20}"
            )
        return "\n".join(lines)


def _norm_cdf(x: float) -> float:
    """Approximate standard normal CDF."""
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))