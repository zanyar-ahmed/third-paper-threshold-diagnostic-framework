import numpy as np
from headroom.clustered import clustered_verdict, effective_blocks, fewest_effective_over_cuts, gain_interval, gain_over_every_cut


def data(seed, n=400, G=15):
    r = np.random.default_rng(seed)
    return r, r.integers(0, 12, n) / 3, r.integers(0, 2, n), r.integers(0, G, n)


def test_every_cut_matches_direct_calculation():
    for seed in range(5):
        r, s, y, b = data(seed)
        g, rule = 6.5 * y - 1.5, r.integers(0, 2, len(s))
        cuts, m, se = gain_over_every_cut(s, g, rule, b)
        assert len(cuts) == len(np.unique(s)) + 1
        for c, mi, sei in zip(cuts, m, se):
            m2, se2, _ = gain_interval(g * (rule - (s >= c).astype(float)), b)
            assert abs(mi - m2) < 1e-10 and abs(sei - se2) < 1e-10


def test_one_flow_per_block_is_the_usual_standard_error():
    d = np.random.default_rng(0).normal(size=500)
    m, se, G = gain_interval(d, np.arange(500))
    assert G == 500 and np.isclose(m, d.mean()) and np.isclose(se, d.std(ddof=1) / 500**0.5)


def test_duplicating_flows_inside_blocks_adds_no_confidence():
    d = np.random.default_rng(1).normal(size=60)
    b = np.arange(60)
    assert np.allclose(gain_interval(d, b)[:2], gain_interval(np.tile(d, 50), np.tile(b, 50))[:2])


def test_clear_cases():
    r = np.random.default_rng(2)
    n = 20000
    b, s, h = np.repeat(np.arange(200), 100), r.random(n), r.integers(0, 2, n)
    y = (r.random(n) < 0.05 + 0.9 * h).astype(int)       # hidden feature decides
    assert clustered_verdict(s, y, [h], 0.0, 0.1, 6.5, 1.5, b)["verdict"] == "headroom"
    y = (r.random(n) < np.where(s > 0.5, 0.95, 0.05)).astype(int)  # score decides
    assert clustered_verdict(s, y, [s > 0.52], 0.5, 0.1, 6.5, 1.5, b)["verdict"] == "adequate"


def test_effective_blocks():
    assert np.isclose(effective_blocks(np.ones(40), np.arange(40)), 40)
    assert effective_blocks(np.r_[np.full(1000, 5.0), np.zeros(99)], np.r_[np.zeros(1000), 1:100]) == 1
    assert effective_blocks(np.zeros(10), np.arange(10)) == 0


def test_one_big_burst_never_gives_a_firm_verdict():
    r = np.random.default_rng(3)
    b = np.repeat(np.arange(100), 50)
    y = (b == 7).astype(int); s = r.random(len(b))
    for delta in (0.0001, 10):
        assert clustered_verdict(s, y, [y], np.inf, delta, 6.5, 1.5, b)["verdict"] == "inconclusive"


def test_fewest_effective_blocks_matches_direct_calculation():
    for seed in range(5):
        r, s, y, b = data(seed)
        g, rule = 6.5 * y - 1.5, r.integers(0, 2, len(s))
        direct = min(effective_blocks(g * (rule - (s >= c).astype(float)), b)
                     for c in np.append(np.unique(s), np.inf))
        assert abs(fewest_effective_over_cuts(s, g, rule, b) - direct) < 1e-8
