"""E1b: how often can a threshold be certified without training RL, and is the certificate honest?

For each random response problem the exact headroom is known. The certificate only uses
simulated scenarios: hindsight-optimal return minus the frozen threshold's return.
delta is a fraction of the value range between never responding and the hindsight optimum.
"""
import csv
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.stats import norm

from headroom.sequential import lagged_bound, make_seq

N, PER = 20_000, 150


def one(job):
    family, seed = job
    rng = np.random.default_rng(seed)
    env = make_seq(family, rng); t = env.truth()
    never = env.memoryless_values(np.zeros((1, 6), int))[0]
    gap, _ = env.clairvoyant_gap(t["best_cut"], N, rng)
    ucb = gap.mean() + norm.ppf(0.95) * gap.std(ddof=1) / np.sqrt(N)
    keep = ["shape_gap", "info_gap", "memory_gap", "planning_gap", "headroom"]
    return dict(family=family, seed=seed, scale=t["threshold"] + gap.mean() - never, never=never,
                best_threshold=t["threshold"], certificate_ucb=ucb,
                **{f"lag{k}_gap": lagged_bound(env, k) - t["threshold"] for k in (0, 1, 2)}, **{k: t[k] for k in keep})


if __name__ == "__main__":
    fams = ["independent", "drift", "visible", "adaptive"]
    with Pool(7) as pool:
        rows = pool.map(one, [(f, 10_000 * i + s) for i, f in enumerate(fams) for s in range(PER)])
    with open(Path(__file__).parents[1] / "results" / "e1_sequential.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    rows = [r for r in rows if r["scale"] > 1e-6]  # drop problems where responding never pays
    print("counts at delta = 10% of scale. certified columns: full hindsight, then state revealed with lag 0, 1, 2")
    for fam in fams:
        r = [x for x in rows if x["family"] == fam]; sc = np.array([x["scale"] for x in r])
        g = lambda k: np.array([x[k] for x in r]) / sc
        med = " ".join(f"{k}={100*np.median(g(k + '_gap')):.1f}%" for k in ["shape", "info", "memory", "planning"])
        ok = g("headroom") < 0.1
        cert = [g(k) < 0.1 for k in ("certificate_ucb", "lag0_gap", "lag1_gap", "lag2_gap")]
        print(f"{fam:<12} n={len(r)} truly adequate {ok.sum()} certified {[int(c.sum()) for c in cert]} "
              f"wrong {[int((c & ~ok).sum()) for c in cert]}  median {med}")
