"""Three-way verdict on whether a threshold leaves more than `delta` reward unclaimed.

All candidate rules and the reference threshold must be frozen on separate data.
Both error statements are intersection-union tests:

* ADEQUATE requires every candidate's gain over ONE frozen threshold to be below delta.
  If some candidate truly beats the best threshold by >= delta it also beats the frozen
  one by >= delta, so a single level-alpha bound must fail. No correction is needed.
* HEADROOM requires one candidate to beat EVERY threshold by more than delta. If it does
  not truly beat the best threshold by more than delta, the single bound against that best
  threshold must fail. No correction over thresholds; Bonferroni over the K candidates.
"""
import numpy as np
from scipy.stats import norm

ADEQUATE, HEADROOM, INCONCLUSIVE = "adequate", "headroom", "inconclusive"


def half_width(var, n, width, level, method):
    """One-sided bound for the mean of i.i.d. values lying in an interval of length `width`."""
    if method == "hoeffding":
        return np.full_like(np.asarray(var, float), width * np.sqrt(np.log(1 / level) / (2 * n)))
    if method == "bernstein":  # Maurer & Pontil (2009), finite-sample
        L = np.log(2 / level)
        return np.sqrt(2 * var * L / n) + 7 * width * L / (3 * (n - 1))
    if method == "normal":  # asymptotic only
        return norm.ppf(1 - level) * np.sqrt(var / n)
    raise ValueError(method)


def verdict(score, y, alerts, ref_cut, delta, a, b, alpha=0.05, method="bernstein", w=None):
    """score: 1-D scores. alerts: list of 0/1 arrays, one per frozen candidate rule.
    ref_cut: frozen threshold (alert when score >= ref_cut).
    w: optional number of identical flows each row stands for."""
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    n = w.sum()
    g = a * y - b
    width = 2 * max(a - b, b)  # range of g * (rule - threshold)
    ref = score >= ref_cut

    upper = 0.0
    for r in alerts:
        d = g * (r.astype(float) - ref)
        mean = (w * d).sum() / n
        var = max((w * d**2).sum() / n - mean**2, 0) * n / (n - 1)
        upper = max(upper, float(mean + half_width(var, n, width, alpha, method)))

    # paired comparison with every distinct threshold, via cumulative sums over sorted scores
    order = np.argsort(score, kind="stable")
    s, gs, ws = score[order], g[order], w[order]
    starts = np.append(np.flatnonzero(np.r_[True, s[1:] != s[:-1]]), len(s))
    lower = -np.inf
    for r in alerts:
        rs = r[order].astype(float)
        below, above = gs * rs, gs * (rs - 1)
        def split_sums(lo, hi):
            c1 = np.r_[0.0, np.cumsum(ws * lo)]
            c2 = np.r_[0.0, np.cumsum(ws * hi)]
            return c1[starts] + (c2[-1] - c2[starts])
        mean = split_sums(below, above) / n
        var = (split_sums(below**2, above**2) / n - mean**2) * n / (n - 1)
        lcb = mean - half_width(np.maximum(var, 0), n, width, alpha / len(alerts), method)
        lower = max(lower, float(lcb.min()))

    v = ADEQUATE if upper < delta else HEADROOM if lower > delta else INCONCLUSIVE
    return dict(verdict=v, lower=lower, upper=upper)
