import itertools
import numpy as np
import pytest
from headroom.sequential import make_seq

FAMILIES = ["independent", "drift", "visible", "adaptive"]


@pytest.mark.parametrize("family", FAMILIES)
def test_values_are_nested_and_gaps_match_the_family(family):
    rng = np.random.default_rng(0)
    for _ in range(15):
        env = make_seq(family, rng)
        assert np.allclose(env.trans.sum(2), 1) and np.allclose(env.obs.sum(2), 1)
        t = env.truth()
        assert min(t["shape_gap"], t["info_gap"], t["memory_gap"], t["planning_gap"]) > -1e-9
        if family in ("independent", "drift"):
            assert t["planning_gap"] < 1e-9  # actions change nothing later
        if family == "independent":
            assert t["memory_gap"] < 1e-9


def test_history_value_matches_brute_force_policy_search():
    rng = np.random.default_rng(1)
    env = make_seq("adaptive", rng, horizon=2, levels=3, extra=1)
    env.obs = env.obs.reshape(2, 3, 3, -1).sum(3)  # drop the hidden feature
    best = -np.inf
    for first in itertools.product([0, 1], repeat=3):
        for second in itertools.product([0, 1], repeat=9):
            v = 0.0
            for s, o in itertools.product(range(3), range(3)):
                p = env.start[s] * env.obs[0, s, o]; a = first[o]
                v += p * env.rew[s, a]
                for z, o2 in itertools.product(range(3), range(3)):
                    v += p * env.trans[a, s, z] * env.obs[a, z, o2] * env.rew[z, second[3 * o + o2]]
            best = max(best, v)
    assert np.isclose(best, env.history_values()[0])


@pytest.mark.parametrize("family", FAMILIES)
def test_simulation_agrees_with_exact_value_and_bound_holds(family):
    rng = np.random.default_rng(2)
    for _ in range(4):
        env = make_seq(family, rng); t = env.truth()
        gap, ret = env.clairvoyant_gap(t["best_cut"], 40_000, rng)
        assert abs(ret.mean() - t["threshold"]) < 5 * ret.std() / 200
        assert gap.min() > -1e-9
        assert gap.mean() + 4 * gap.std() / 200 >= t["headroom"]


@pytest.mark.parametrize("family", FAMILIES)
def test_lagged_bounds_tighten_toward_the_true_value(family):
    from headroom.sequential import lagged_bound
    rng = np.random.default_rng(3)
    for _ in range(15):
        env = make_seq(family, rng)
        b = [lagged_bound(env, k) for k in (0, 1, 2)]
        v = env.history_values()[0]
        assert b[0] >= b[1] - 1e-9 and b[1] >= b[2] - 1e-9 and b[2] >= v - 1e-9
    env = make_seq(family, rng, horizon=2)  # with two steps, lag 2 reveals nothing
    assert np.isclose(lagged_bound(env, 2), env.history_values()[0])
