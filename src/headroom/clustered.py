"""Verdict for flows that arrive in dependent bursts.

Flows are grouped into blocks (for example time windows). Blocks are treated as independent;
flows inside a block may depend on each other in any way. The estimand stays the mean gain per
flow, a ratio (sum of block gains / sum of block sizes), with a linearised block-level standard
error and a t quantile with G - 1 degrees of freedom. This is asymptotic in the number of blocks,
not finite-sample: its error rate has to be checked by simulation at realistic block counts.
The intersection-union logic is the same as in verdict.py.
"""
import numpy as np
from scipy.stats import t as student

from .verdict import ADEQUATE, HEADROOM, INCONCLUSIVE


def _se(q_dd, q_dn, q_nn, mean, n, G):
    ss = q_dd - 2 * mean * q_dn + mean**2 * q_nn  # sum over blocks of (D_c - mean * N_c)^2
    return np.sqrt(np.maximum(ss, 0) * G / (G - 1)) / n


def gain_interval(d, block):
    """Mean of d per flow and its block-level standard error."""
    _, c = np.unique(block, return_inverse=True)
    D, N = np.bincount(c, weights=d), np.bincount(c).astype(float)
    n, G = N.sum(), len(N)
    m = D.sum() / n
    return float(m), float(_se(D @ D, D @ N, N @ N, m, n, G)), G


def gain_over_every_cut(score, g, rule, block):
    """Gain of `rule` over each distinct threshold: (cuts, mean, standard error).

    Raising the cut past one flow changes the gain of that flow's block only, so all block-level
    sums of squares are updated by cumulative sums. Exact at every cut, O(n log n).
    """
    _, c = np.unique(block, return_inverse=True)
    N = np.bincount(c).astype(float)
    n, G = N.sum(), len(N)
    order = np.argsort(score, kind="stable")
    s, gs, cs = score[order], g[order], c[order]
    D0 = np.bincount(c, weights=g * (rule.astype(float) - 1), minlength=G)  # cut = -inf
    # running sum of g inside each block, excluding the current flow
    by_block = np.argsort(cs, kind="stable")
    run = np.cumsum(gs[by_block]) - gs[by_block]
    first = np.r_[0, np.cumsum(N)[:-1]].astype(int)
    prev = np.empty(len(gs))
    prev[by_block] = run - run[first][cs[by_block]]
    d_prev = D0[cs] + prev
    q_dd = np.r_[0.0, np.cumsum(2 * d_prev * gs + gs**2)] + D0 @ D0
    q_dn = np.r_[0.0, np.cumsum(N[cs] * gs)] + D0 @ N
    mean = (np.r_[0.0, np.cumsum(gs)] + D0.sum()) / n
    starts = np.append(np.flatnonzero(np.r_[True, s[1:] != s[:-1]]), len(s))
    m = mean[starts]
    return np.append(s[starts[:-1]], np.inf), m, _se(q_dd[starts], q_dn[starts], N @ N, m, n, G)


MIN_EFFECTIVE = 50  # chosen on experiments/e2a_bursts.py, checked on e2b_guard.py


def effective_blocks(d, block):
    """How many equally large blocks the evidence amounts to: (sum |D|)^2 / sum D^2, where
    |D| is the total absolute gain in a block. A few huge bursts give a small number, and so does
    a comparison in which the two rules almost never differ."""
    _, c = np.unique(block, return_inverse=True)
    D = np.bincount(c, weights=np.abs(d))
    return float(D.sum() ** 2 / (D @ D)) if D.any() else 0.0


def fewest_effective_over_cuts(score, g, rule, block):
    """Smallest effective_blocks of `rule` against any distinct threshold. The best threshold is
    unknown, so a HEADROOM verdict needs enough blocks at every cut, not only the tightest one."""
    _, c = np.unique(block, return_inverse=True)
    G = c.max() + 1
    order = np.argsort(score, kind="stable")
    s, cs = score[order], c[order]
    rule = np.asarray(rule, float)
    A0 = np.bincount(c, weights=np.abs(g) * (1 - rule), minlength=G)  # cut = -inf
    step = np.abs(g[order]) * (2 * rule[order] - 1)  # flow moves from alerted to silent
    by_block = np.argsort(cs, kind="stable")
    run = np.cumsum(step[by_block]) - step[by_block]
    first = np.r_[0, np.cumsum(np.bincount(c))[:-1]].astype(int)
    prev = np.empty(len(step))
    prev[by_block] = run - run[first][cs[by_block]]
    tot = np.r_[0.0, np.cumsum(step)] + A0.sum()
    sq = np.r_[0.0, np.cumsum(2 * (A0[cs] + prev) * step + step**2)] + A0 @ A0
    starts = np.append(np.flatnonzero(np.r_[True, s[1:] != s[:-1]]), len(s))
    tot, sq = tot[starts], sq[starts]
    return float(np.where(sq > 1e-6, tot**2 / np.maximum(sq, 1e-6), 0).min())


def clustered_verdict(score, y, alerts, ref_cut, delta, a, b, block, alpha=0.05,
                      min_effective=MIN_EFFECTIVE):
    """Neither firm verdict is given unless the comparison behind it rests on at least
    `min_effective` effective blocks. For ADEQUATE that must hold for every candidate."""
    g = a * np.asarray(y, float) - b
    ref = score >= ref_cut
    G = len(np.unique(block))
    upper, eff_up = 0.0, np.inf
    for r in alerts:
        d = g * (r.astype(float) - ref)
        eff_up = min(eff_up, effective_blocks(d, block))
        m, se, _ = gain_interval(d, block)
        upper = max(upper, m + student.ppf(1 - alpha, G - 1) * se)
    lower, eff_lo, headroom = -np.inf, 0.0, False
    for r in alerts:
        _, m, se = gain_over_every_cut(score, g, r, block)
        lcb = m - student.ppf(1 - alpha / len(alerts), G - 1) * se
        k = int(lcb.argmin())
        eff = fewest_effective_over_cuts(score, g, r, block)
        headroom |= bool(lcb[k] > delta and eff >= min_effective)
        if lcb[k] > lower:
            lower, eff_lo = float(lcb[k]), eff
    adequate = upper < delta and eff_up >= min_effective
    v = ADEQUATE if adequate else HEADROOM if headroom else INCONCLUSIVE
    return dict(verdict=v, lower=lower, upper=float(upper), blocks=G,
                effective_upper=eff_up, effective_lower=eff_lo)
