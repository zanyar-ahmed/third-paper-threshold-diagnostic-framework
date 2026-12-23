"""E2b. Does the minimum-effective-blocks guard hold on burst patterns not used to choose it?

New here: gamma and Pareto block sizes, gains that vary between bursts (some bursts are ones the
candidate gets wrong), and other block counts. True gain known; delta equals it (hardest case).
"""
import csv, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import t as student
sys.path.insert(0, "src")
from headroom.clustered import MIN_EFFECTIVE
REPS = 4000


def cell(args):
    G, p, kind, seed = args
    r = np.random.default_rng(10_000 + seed)
    N = {"gamma": lambda s: r.gamma(0.5, 200, s), "pareto": lambda s: 20 * (1 + r.pareto(2.5, s)),
         "even": lambda s: np.full(s, 100.0)}[kind]((REPS, G)).astype(int) + 1
    on = r.random((REPS, G)) < p
    right = r.beta(2, 1, (REPS, G))                      # burst-specific precision, mean 2/3
    k = r.binomial(N, np.where(on, 0.9, 0.01)); hit = r.binomial(k, right)
    truth = (11 * 2 / 3 - 1) * (p * 0.9 + (1 - p) * 0.01)
    D = 11.0 * hit - k; A = 10.0 * hit + (k - hit)       # A = total absolute gain
    n = N.sum(1); m = D.sum(1) / n
    se = np.sqrt(((D - m[:, None] * N) ** 2).sum(1) * G / (G - 1)) / n
    h = student.ppf(.95, G - 1) * se
    ok = A.sum(1) ** 2 / np.maximum((A**2).sum(1), 1e-9) >= MIN_EFFECTIVE
    lo, hi = m + h < truth, m - h > truth
    return dict(blocks=G, burst_share=p, sizes=kind, guard_passes=ok.mean(),
                adequate_unguarded=lo.mean(), adequate=(lo & ok).mean(),
                headroom_unguarded=hi.mean(), headroom=(hi & ok).mean())


if __name__ == "__main__":
    grid = [(G, p, k) for G in (50, 200, 600, 2000) for p in (.03, .1, .4) for k in ("even", "gamma", "pareto")]
    with ProcessPoolExecutor(4) as ex:
        rows = list(ex.map(cell, [(*g, i) for i, g in enumerate(grid)]))
    with open("results/e2b_guard.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows(rows)
    import pandas as pd
    print(pd.DataFrame(rows).round(3).to_string(index=False))
