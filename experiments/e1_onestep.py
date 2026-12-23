"""E1a: error rates of the three-way verdict on one-step problems with known headroom.

Each repetition draws a new problem, fits rules on one sample and judges on a second sample of
the same size. Because states are finite, samples are drawn as cell counts (exactly equivalent).
library 'fitted': rules learned from data. library 'ideal': the true best rules, which puts the
library headroom exactly on the boundary when headroom = delta (the hardest case for ADEQUATE).
"""
import csv, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.stats import chi2

from headroom.onestep import A, B, OneStep, make
from headroom.policies import table_rule
from headroom.verdict import verdict

DELTA, REPS, M, K = 0.1, 1000, 12, 6
KINDS = ["shape", "info", "both", "rare"]
RATIOS = [0, 0.5, 1, 1.5, 2, 3]
SIZES = [300, 1000, 3000, 10_000, 30_000, 100_000]
METHODS = ["hoeffding", "bernstein", "normal"]
I, J = [x.ravel() for x in np.indices((M, K))]


def problem(kind, target, rng):
    if kind == "rare":  # all headroom sits in one rare state that is always an attack
        env = make("harmless", 0, rng); p, eta = env.p.copy(), env.eta.copy()
        q = target / (A - B)
        # The lowest score bin holds 40% of traffic, almost all harmless, so no score rule
        # should alert there; one hidden value inside it, with probability q, is always an attack.
        p[1:] *= 0.6 / p[1:].sum()
        p[0] = 0.4 - q; p[0, 0] = 0; p[0] /= K - 1; p[0, 0] = q
        eta[0] = 0.02; eta[0, 0] = 1.0
        return OneStep(p, eta)
    if target == 0:
        return make("harmless", 0, rng)
    return make(kind, target, rng)


def counts(env, n, rng):
    c = rng.multinomial(n, env.p.ravel())
    k = rng.binomial(c, env.eta.ravel())
    return np.r_[c - k, k]  # rows: label 0 cells then label 1 cells


def a1_test(w):
    """Likelihood-ratio test that the label is independent of the feature given the score."""
    c0, c1 = w[: M * K].reshape(M, K), w[M * K:].reshape(M, K)
    n = c0 + c1
    rate = c1.sum(1, keepdims=True) / np.maximum(n.sum(1, keepdims=True), 1)
    stat = 0.0
    for obs, r in ((c0, 1 - rate), (c1, rate)):
        exp = n * r; ok = obs > 0
        stat += 2 * (obs[ok] * np.log(obs[ok] / exp[ok])).sum()
    used = (rate > 0) & (rate < 1)
    df = (np.maximum((n > 0).sum(1) - 1, 0) * used.ravel()).sum()
    return df > 0 and chi2.sf(stat, df) < 0.05


def cell(job):
    kind, ratio, n, library, seed = job
    rng = np.random.default_rng(seed)
    score, y = np.r_[I, I], np.repeat([0, 1], M * K)
    out = {m: np.zeros(5) for m in METHODS}
    base = np.zeros(3); used = 0; lib_gap = 0.0; g = A * y - B
    tries = 0
    while used < REPS:
        tries += 1
        if tries > 200 * REPS:
            raise RuntimeError(f"cannot build problems for {job}")
        env = problem(kind, ratio * DELTA, rng)
        if env is None:
            continue
        t = env.truth(); gain = env.p * (A * env.eta - B)
        if abs(t["headroom"] - ratio * DELTA) > 1e-6:
            continue
        used += 1
        fit, ev = counts(env, n, rng), counts(env, n, rng)
        tails = lambda w: np.append(np.bincount(score, w * g, M)[::-1].cumsum()[::-1], 0)
        if library == "ideal":
            by_s, by_all = (gain.sum(1) > 0).astype(int), (gain.ravel() > 0).astype(int)
            cut = np.append(gain.sum(1)[::-1].cumsum()[::-1], 0).argmax()
        else:
            tot_s = np.bincount(score, fit * g, M); tot = np.bincount(np.r_[I * K + J, I * K + J], fit * g, M * K)
            by_s, by_all = (tot_s > 0).astype(int), (tot > 0).astype(int)
            cut = tails(fit).argmax()
        rules = [by_s[I], by_all]
        best = max((gain.ravel() * r).sum() for r in rules)
        gk = max(0.0, best - t["threshold"]); lib_gap += gk
        for m in METHODS:
            v = verdict(score, y, [np.r_[r, r] for r in rules], cut, DELTA, A, B, method=m, w=ev)["verdict"]
            out[m] += [v == "adequate", v == "headroom", v == "inconclusive",
                       v == "adequate" and gk >= DELTA - 1e-9, v == "headroom" and t["headroom"] <= DELTA + 1e-9]
        # simple alternatives an analyst might use
        rich = (ev * g * np.r_[by_all, by_all]).sum() / n; thr = tails(ev).max() / n
        base += [a1_test(ev), rich > thr, rich - thr > DELTA]
    rows = [dict(kind=kind, ratio=ratio, n=n, library=library, method=m, reps=REPS, library_headroom=lib_gap / REPS,
                 adequate=o[0] / REPS, headroom=o[1] / REPS, inconclusive=o[2] / REPS,
                 false_adequate=o[3] / REPS, false_headroom=o[4] / REPS) for m, o in out.items()]
    for m, x in zip(["A1 significance test", "any improvement", "improvement above delta"], base):
        rows.append(dict(kind=kind, ratio=ratio, n=n, library=library, method=m, reps=REPS,
                         library_headroom=lib_gap / REPS, headroom=x / REPS, adequate=1 - x / REPS))
    return rows


if __name__ == "__main__":
    jobs = [(k, r, n, lib) for k in KINDS for r in RATIOS for n in SIZES for lib in ("fitted", "ideal")]
    jobs = [(*j, 1000 + i) for i, j in enumerate(jobs)]
    with Pool(7) as pool:
        rows = [r for part in pool.imap_unordered(cell, jobs) for r in part]
    rows.sort(key=lambda r: (r["library"], r["kind"], r["ratio"], r["n"], r["method"]))
    path = Path(__file__).parents[1] / "results" / "e1_onestep.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["library", "kind", "ratio", "n", "method", "reps", "library_headroom",
                                          "adequate", "headroom", "inconclusive", "false_adequate", "false_headroom"])
        w.writeheader(); w.writerows(rows)
    print(len(rows), "rows")
