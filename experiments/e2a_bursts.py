"""E2a. Error rates under bursts, with the true gain known exactly.

A flow's block is quiet or an attack burst. In a burst a hidden feature is 1 for almost all flows
and they are attacks. The candidate alerts on the hidden feature; the score is noise. The true gain
is computed from the generator, and delta is set exactly to it: the hardest case, where either
decisive verdict should occur at most about 5% of the time.
"""
import csv, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import t as student
sys.path.insert(0, "src")
from headroom.clustered import gain_interval
from headroom.verdict import half_width

A, B, REPS = 11.0, 1.0, 4000


def cell(args):
    G, burst, heavy, seed = args
    r = np.random.default_rng(seed)
    q0, q1 = 0.02, 0.95  # P(alert) in quiet and burst blocks; alerts are right 60% of the time
    size = lambda: np.maximum(1, r.lognormal(4, 1.2 if heavy else 0.2, G)).astype(int)
    sizes = [size() for _ in range(REPS)]
    # sizes do not depend on the burst state, so the mean gain per flow is exact
    truth = (A * 0.6 - B) * (burst * q1 + (1 - burst) * q0)
    out = dict(iid=[0, 0], block=[0, 0])
    for N in sizes:
        on = r.random(G) < burst
        k = r.binomial(N, np.where(on, q1, q0)); hit = r.binomial(k, 0.6)
        D, n = A * hit - B * k, N.sum()
        m = D.sum() / n
        var = (hit * (A - B) ** 2 + (k - hit) * B**2).sum() / n - m**2
        h = float(half_width(var, n, 2 * (A - B), 0.05, "bernstein"))
        res = D - m * N
        hc = student.ppf(.95, G - 1) * np.sqrt((res @ res) * G / (G - 1)) / n
        for name, w in (("iid", h), ("block", hc)):
            out[name][0] += m + w < truth; out[name][1] += m - w > truth
    return [dict(blocks=G, burst_share=burst, uneven_blocks=heavy, method=k,
                 false_adequate=v[0] / REPS, false_headroom=v[1] / REPS) for k, v in out.items()]


if __name__ == "__main__":
    grid = [(G, p, h) for G in (30, 100, 300, 1000) for p in (.05, .2, .5) for h in (False, True)]
    with ProcessPoolExecutor(6) as ex:
        rows = [x for c in ex.map(cell, [(*g, i) for i, g in enumerate(grid)]) for x in c]
    with open("results/e2a_bursts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows(rows)
    for x in rows: print(*x.values())
