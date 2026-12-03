"""Readable binomial intervals; zero trials give NaN, invalid counts raise."""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import beta, norm


def validate_counts(k, n, alpha):
    """Broadcast scalar/array counts; require finite nonnegative integers."""
    if not np.isscalar(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one.")
    k, n = np.broadcast_arrays(np.asarray(k, dtype=float), np.asarray(n, dtype=float))
    if (np.any(~np.isfinite(k)) or np.any(~np.isfinite(n))
            or np.any(k < 0) or np.any(n < 0) or np.any(k > n)
            or np.any(k != np.floor(k)) or np.any(n != np.floor(n))):
        raise ValueError("Require integer counts with 0 <= k <= n.")
    # NaN denominators make all zero-trial estimates and bounds undefined.
    return k, np.where(n == 0, np.nan, n)


def wald_interval(k, n, alpha=0.05):
    """Untruncated normal interval: may leave [0,1] or collapse at k=0,n."""
    k, n = validate_counts(k, n, alpha)
    p_hat = k / n
    z = norm.ppf(1 - alpha / 2)
    standard_error = np.sqrt(p_hat * (1 - p_hat) / n)
    return p_hat - z * standard_error, p_hat + z * standard_error


def wilson_interval(k, n, alpha=0.05):
    """Wilson score interval, without continuity correction."""
    k, n = validate_counts(k, n, alpha)
    p_hat = k / n
    z = norm.ppf(1 - alpha / 2)
    denominator = 1 + z**2 / n
    center = (p_hat + z**2 / (2 * n)) / denominator
    half_width = z * np.sqrt(p_hat * (1 - p_hat) / n + z**2 / (4 * n**2)) / denominator
    lower = np.clip(center - half_width, 0, 1)
    upper = np.clip(center + half_width, 0, 1)
    lower = np.where((k == 0) & np.isfinite(n), 0.0, lower)
    upper = np.where(k == n, 1.0, upper)
    return lower, upper


def clopper_pearson_interval(k, n, alpha=0.05):
    """Equal-tailed exact interval: binomial coverage is at least nominal."""
    k, n = validate_counts(k, n, alpha)
    # Safe parameters avoid evaluating Beta quantiles with zero shape parameters.
    lower = beta.ppf(alpha / 2, np.maximum(k, 1), n - k + 1)
    upper = beta.ppf(1 - alpha / 2, k + 1, np.maximum(n - k, 1))
    lower = np.where((k == 0) & np.isfinite(n), 0.0, lower)
    upper = np.where(k == n, 1.0, upper)
    return lower, upper


METHODS = {"Wald": wald_interval, "Wilson": wilson_interval,
           "Clopper\u2013Pearson": clopper_pearson_interval}


def newcombe_interval(k_a, n_a, k_b, n_b, alpha=0.05):
    """Signed A minus B difference and Newcombe (Wilson, uncorrected) bounds."""
    lower_a, upper_a = wilson_interval(k_a, n_a, alpha)
    lower_b, upper_b = wilson_interval(k_b, n_b, alpha)
    k_a, n_a = validate_counts(k_a, n_a, alpha)
    k_b, n_b = validate_counts(k_b, n_b, alpha)
    p_a, p_b = k_a / n_a, k_b / n_b
    difference = p_a - p_b
    lower = difference - np.sqrt((p_a - lower_a)**2 + (upper_b - p_b)**2)
    upper = difference + np.sqrt((upper_a - p_a)**2 + (p_b - lower_b)**2)
    return difference, lower, upper


def classification_intervals(counts, alpha=0.05):
    rows = []
    for group in counts.itertuples(index=False):
        for metric, k, n in [("TPR", group.TP, group.actual_positives),
                             ("FPR", group.FP, group.actual_negatives)]:
            for method, interval in METHODS.items():
                lower, upper = interval(k, n, alpha)
                rows.append(dict(age_group=group.age_group, metric=metric,
                                 successes=k, trials=n, estimate=k / n if n else np.nan,
                                 method=method, lower_bound=float(lower),
                                 upper_bound=float(upper), width=float(upper - lower)))
    return pd.DataFrame(rows)


def pairwise_comparisons(counts, alpha=0.05):
    rows = []
    for metric, success, trials in [("TPR", "TP", "actual_positives"),
                                    ("FPR", "FP", "actual_negatives")]:
        for a, b in combinations(counts.to_dict("records"), 2):
            difference, lower, upper = newcombe_interval(a[success], a[trials], b[success], b[trials], alpha)
            defined = np.isfinite(lower) and np.isfinite(upper)
            rows.append(dict(metric=metric, group_A=a["age_group"], group_B=b["age_group"],
                             successes_A=a[success], trials_A=a[trials],
                             successes_B=b[success], trials_B=b[trials],
                             difference=float(difference), lower_bound=float(lower),
                             upper_bound=float(upper),
                             contains_zero=bool(lower <= 0 <= upper) if defined else None))
    return pd.DataFrame(rows)


