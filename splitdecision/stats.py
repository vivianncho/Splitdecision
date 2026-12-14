"""Statistics for A/B tests, written to be readable rather than clever.

Every function returns plain dicts so the app, notebooks and tests all share
one source of truth.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats


def proportion_test(conv_a: int, n_a: int, conv_b: int, n_b: int, alpha: float = 0.05) -> dict:
    """Two-sided two-proportion z-test for a conversion metric (B vs A)."""
    if min(n_a, n_b) == 0:
        raise ValueError("Each variant needs at least one user")
    p_a, p_b = conv_a / n_a, conv_b / n_b
    pooled = (conv_a + conv_b) / (n_a + n_b)
    se_pooled = math.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    z = (p_b - p_a) / se_pooled if se_pooled else 0.0
    p_value = 2 * (1 - stats.norm.cdf(abs(z)))
    se_diff = math.sqrt(p_a * (1 - p_a) / n_a + p_b * (1 - p_b) / n_b)
    z_crit = stats.norm.ppf(1 - alpha / 2)
    diff = p_b - p_a
    return {
        "rate_a": p_a, "rate_b": p_b, "abs_lift": diff,
        "rel_lift": diff / p_a if p_a else float("nan"),
        "ci_low": diff - z_crit * se_diff, "ci_high": diff + z_crit * se_diff,
        "z": z, "p_value": p_value, "significant": bool(p_value < alpha),
    }


def mean_test(a: np.ndarray, b: np.ndarray, alpha: float = 0.05) -> dict:
    """Welch's t-test for a continuous metric such as revenue or minutes."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    t, p = stats.ttest_ind(b, a, equal_var=False)
    diff = b.mean() - a.mean()
    se = math.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    z_crit = stats.norm.ppf(1 - alpha / 2)
    return {
        "mean_a": a.mean(), "mean_b": b.mean(), "abs_lift": diff,
        "rel_lift": diff / a.mean() if a.mean() else float("nan"),
        "ci_low": diff - z_crit * se, "ci_high": diff + z_crit * se,
        "t": float(t), "p_value": float(p), "significant": bool(p < alpha),
    }


def cuped_adjust(metric: np.ndarray, pre_metric: np.ndarray) -> np.ndarray:
    """CUPED: remove variance explained by a pre-experiment covariate.

    Y_adj = Y - theta * (X - mean(X)), theta = cov(X, Y) / var(X).
    The mean is unchanged, the variance shrinks, so tests need fewer users.
    """
    y, x = np.asarray(metric, float), np.asarray(pre_metric, float)
    var_x = x.var(ddof=1)
    if var_x == 0:
        return y
    theta = np.cov(x, y, ddof=1)[0, 1] / var_x
    return y - theta * (x - x.mean())


def required_sample_size(baseline: float, mde_rel: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Users needed per variant to detect a relative lift on a conversion rate."""
    p1 = baseline
    p2 = baseline * (1 + mde_rel)
    if not 0 < p1 < 1 or not 0 < p2 < 1:
        raise ValueError("Rates must be between 0 and 1")
    z_a = stats.norm.ppf(1 - alpha / 2)
    z_b = stats.norm.ppf(power)
    p_bar = (p1 + p2) / 2
    num = (z_a * math.sqrt(2 * p_bar * (1 - p_bar)) + z_b * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    return math.ceil(num / (p2 - p1) ** 2)


def sample_ratio_mismatch(n_a: int, n_b: int, expected_share_a: float = 0.5, threshold: float = 0.001) -> dict:
    """Chi-square check that traffic split matches the plan. A failure means
    the assignment is broken and the result should not be trusted."""
    total = n_a + n_b
    expected = [total * expected_share_a, total * (1 - expected_share_a)]
    chi2, p = stats.chisquare([n_a, n_b], expected)
    return {"chi2": float(chi2), "p_value": float(p), "mismatch": bool(p < threshold)}


def verdict(result: dict, srm: dict | None = None, metric_name: str = "conversion") -> str:
    """One plain-English sentence a stakeholder can read."""
    if srm and srm["mismatch"]:
        return ("Stop: the traffic split doesn't match the plan (sample ratio mismatch), "
                "so fix assignment before reading results.")
    lift = result["rel_lift"] * 100
    if not result["significant"]:
        return (f"No clear winner yet: B moved {metric_name} by {lift:+.1f}%, "
                f"but p = {result['p_value']:.3f}, so this could be noise.")
    direction = "Ship B" if lift > 0 else "Keep A"
    return f"{direction}: B changed {metric_name} by {lift:+.1f}% (p = {result['p_value']:.3f})."
