import itertools
import numpy as np
import pytest
from headroom.onestep import A, B, OneStep, make
from headroom.policies import best_cut
from headroom.verdict import half_width, verdict


def test_truth_matches_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(20):
        m, k = 3, 2
        env = OneStep(rng.dirichlet(np.ones(m * k)).reshape(m, k), rng.random((m, k)))
        gain = env.p * (A * env.eta - B)
        t = env.truth()
        rich = max((np.array(r).reshape(m, k) * gain).sum() for r in itertools.product([0, 1], repeat=m * k))
        score = max((np.array(r)[:, None] * gain).sum() for r in itertools.product([0, 1], repeat=m))
        cut = max(gain[c:].sum() for c in range(m + 1))
        assert np.allclose([t["rich"], t["score"], t["threshold"]], [rich, score, cut])
        assert t["clairvoyant"] >= t["rich"] - 1e-12


@pytest.mark.parametrize("kind", ["shape", "info", "both"])
def test_generator_hits_target(kind):
    rng = np.random.default_rng(1)
    hits = 0
    for _ in range(30):
        env = make(kind, 0.1, rng)
        if env is None:
            continue
        hits += 1
        t = env.truth()
        assert abs(t["headroom"] - 0.1) < 1e-9
        if kind == "shape":
            assert t["info_gap"] < 1e-9
        if kind == "info":
            assert t["shape_gap"] < 1e-9
    assert hits > 15


def test_harmless_feature_has_zero_headroom_but_breaks_a1():
    rng = np.random.default_rng(2)
    for _ in range(30):
        env = make("harmless", 0, rng)
        assert env.truth()["headroom"] < 1e-12
        assert np.ptp(env.eta, axis=1).max() > 0.02


def test_verdict_bounds_match_direct_computation():
    rng = np.random.default_rng(3)
    n = 400
    s, y, r = rng.integers(0, 7, n), rng.integers(0, 2, n), rng.integers(0, 2, n)
    out = verdict(s, y, [r], 3, 0.1, A, B, method="bernstein")
    g = A * y - B
    lcb = []
    for c in list(np.unique(s)) + [np.inf]:
        d = g * (r - (s >= c).astype(float))
        lcb.append(d.mean() - half_width(d.var(ddof=1), n, 10.0, 0.05, "bernstein"))
    assert np.isclose(out["lower"], min(lcb))
    assert out["lower"] <= out["upper"]


def test_best_cut():
    s = np.array([0, 1, 2, 3]); y = np.array([0, 0, 1, 1])
    assert best_cut(s, y, A, B) == 2
    assert best_cut(s, np.zeros(4), A, B) == np.inf


def test_weights_equal_repeated_rows():
    rng = np.random.default_rng(4)
    s, y, r = rng.integers(0, 5, 60), rng.integers(0, 2, 60), rng.integers(0, 2, 60)
    w = rng.integers(0, 9, 60)
    one = verdict(s, y, [r], 2, 0.1, A, B, w=w)
    many = verdict(np.repeat(s, w), np.repeat(y, w), [np.repeat(r, w)], 2, 0.1, A, B)
    assert np.isclose(one["lower"], many["lower"]) and np.isclose(one["upper"], many["upper"])
