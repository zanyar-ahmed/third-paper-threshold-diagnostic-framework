"""Small response problems solved exactly, so that every gap is known.

States: 0 benign, 1 attack, 2 compromised. Actions: 0 ignore, 1 respond.
An observation is (score level, hidden feature); policies act after seeing it.
All classes are deterministic. T, S and F are stationary and use the current observation only.
"""
import itertools
from dataclasses import dataclass

import numpy as np


@dataclass
class Seq:
    start: np.ndarray  # [state]
    trans: np.ndarray  # [action, state, next state]
    obs: np.ndarray    # [previous action, state, observation]; first step uses action 0
    rew: np.ndarray    # [state, action]
    levels: int        # number of score levels; observation = level * extra + feature
    extra: int
    horizon: int

    def memoryless_values(self, rules):
        """Exact value of many stationary rules at once. rules: [rule, observation] in {0, 1}."""
        nS = len(self.start)
        respond = np.einsum("aso,ro->ras", self.obs, rules)  # P(respond | prev action, state)
        occ = np.zeros((len(rules), 2, nS)); occ[:, 0] = self.start
        total = np.zeros(len(rules))
        for _ in range(self.horizon):
            act1 = (occ * respond).sum(1)
            act0 = occ.sum(1) - act1
            total += act0 @ self.rew[:, 0] + act1 @ self.rew[:, 1]
            occ = np.stack([act0 @ self.trans[0], act1 @ self.trans[1]], 1)
        return total

    def history_values(self):
        """(optimal, myopic) values over all history-dependent policies, by full enumeration."""
        beliefs, rewards = [], []
        b = np.einsum("s,so->os", self.start, self.obs[0])  # joint P(history, state)
        for t in range(self.horizon):
            beliefs.append(b)
            rewards.append(b @ self.rew)  # [history, action]
            if t < self.horizon - 1:
                nxt = np.einsum("hs,asz,azo->haoz", b, self.trans, self.obs)
                b = nxt.reshape(-1, b.shape[1])
        nO = self.obs.shape[2]
        opt = myo = None
        for t in reversed(range(self.horizon)):
            r = rewards[t]
            greedy = r.argmax(1)
            if opt is None:
                q_o = q_m = r
            else:
                q_o = r + opt.reshape(len(r), 2, nO).sum(2)
                q_m = r + myo.reshape(len(r), 2, nO).sum(2)
            opt, myo = q_o.max(1), q_m[np.arange(len(r)), greedy]
        return opt.sum(), myo.sum()

    def rule_classes(self):
        L, E = self.levels, self.extra
        cuts = np.array([[int(l >= c) for l in range(L) for _ in range(E)] for c in range(L + 1)])
        score = np.array([np.repeat(r, E) for r in itertools.product([0, 1], repeat=L)])
        rich = np.array(list(itertools.product([0, 1], repeat=L * E)))
        return cuts, score, rich

    def truth(self):
        cuts, score, rich = self.rule_classes()
        v = self.memoryless_values(cuts)
        vt, vs, vf = v.max(), self.memoryless_values(score).max(), self.memoryless_values(rich).max()
        vh, vm = self.history_values()
        return dict(threshold=vt, score=vs, rich=vf, history=vh, myopic=vm, best_cut=cuts[v.argmax()],
                    shape_gap=vs - vt, info_gap=vf - vs, memory_gap=vh - vf,
                    planning_gap=vh - vm, headroom=vh - vt)

    def clairvoyant_gap(self, rule, n, rng):
        """Per scenario: (best hindsight return - return of `rule`, return of `rule`), on shared noise."""
        T, nS = self.horizon, len(self.start)
        cum_t, cum_o = self.trans.cumsum(2), self.obs.cumsum(2)
        u0, ut, uo = rng.random(n), rng.random((T, n)), rng.random((T, n))
        pick = lambda cum, u: np.minimum((u[:, None] > cum).sum(1), cum.shape[1] - 1)
        s0 = pick(np.broadcast_to(self.start.cumsum(), (n, nS)), u0)
        s, prev, ret = s0.copy(), np.zeros(n, int), np.zeros(n)
        for t in range(T):
            o = pick(cum_o[prev, s], uo[t]); act = rule[o]
            ret += self.rew[s, act]
            s, prev = pick(cum_t[act, s], ut[t]), act
        best = np.zeros((n, nS))
        for t in reversed(range(T)):
            q = np.empty((n, nS, 2))
            for a in range(2):
                for x in range(nS):
                    q[:, x, a] = self.rew[x, a] + best[np.arange(n), pick(np.broadcast_to(cum_t[a, x], (n, nS)), ut[t])]
            best = q.max(2)
        return best[np.arange(n), s0] - ret, ret


def make_seq(family, rng, horizon=5, levels=3, extra=2):
    """family: independent | drift | visible | adaptive
    independent: state redrawn every step; drift: persistent, but actions change nothing later;
    visible: actions matter and the state is observed; adaptive: actions matter, state hidden,
    and responding makes the attacker look benign for a step."""
    u = rng.uniform
    ca, cc, cr, help_ = u(0.5, 1.5), u(1.5, 4), u(0.2, 0.9), u(0.5, 1)
    rew = np.array([[0, -cr], [-ca, -cr - ca * (1 - help_)], [-cc, -cr - cc * (1 - help_)]])
    start = rng.dirichlet([6, 2, 1])
    on, esc, clear = u(0.05, 0.3), u(0.2, 0.7), u(0.4, 0.95)
    ignore = np.array([[1 - on, on, 0], [0.1, 0.9 * (1 - esc), 0.9 * esc], [0.05, 0, 0.95]])
    respond = ignore.copy()
    if family in ("visible", "adaptive"):
        clean = np.array([1.0, 0, 0])
        respond[1:] = clear * clean + (1 - clear) * ignore[1:]
    if family == "independent":
        ignore = respond = np.tile(start, (3, 1))
    trans = np.stack([ignore, respond])
    # score rises with severity; the hidden feature may add information
    noise = 0.0 if family == "visible" else u(0.3, 1.0)
    level = np.eye(3) if noise == 0 else np.array(
        [[1, noise, noise**2], [noise, 1, noise], [noise**2, noise, 1]])
    level = level / level.sum(1, keepdims=True)
    feat = np.array([[1 - q, q] for q in rng.uniform(0.2, 0.8, 3)]) if rng.random() < 0.5 else np.full((3, 2), 0.5)
    o = np.einsum("sl,se->sle", level, feat).reshape(3, -1)
    after = o.copy()
    if family == "adaptive":
        eps = u(0.3, 0.95)
        after[1:] = eps * o[0] + (1 - eps) * o[1:]
    return Seq(start, trans, np.stack([o, after]), rew, levels, extra, horizon)


def lagged_bound(env, lag):
    """Upper bound on the best history-dependent value: the defender is also told the true
    state from `lag` steps ago (0, 1 or 2). More lag gives a tighter bound. This is an
    information relaxation; lag 1 corresponds to the fast informed bound for POMDPs."""
    R, T, O, H = env.rew, env.trans, env.obs, env.horizon
    nS, nO = len(env.start), O.shape[2]
    step = np.einsum("asz,azo->aszo", T, O)        # P(next state, next obs | action, state)
    p_o = step.sum(2)                              # [action, state, next obs]
    if lag == 0:
        v = np.zeros(nS)
        for _ in range(H):
            v = (R + np.einsum("asz,z->sa", T, v)).max(1)
        return env.start @ v
    first = env.start[:, None] * O[0]              # joint of first state and observation
    if lag == 1:
        bel = np.moveaxis(step, 2, 3)              # [a, s_prev, o, s]
        bel = bel / np.maximum(bel.sum(3, keepdims=True), 1e-300)
        u = np.zeros((2, nS, nO))
        for _ in range(H - 1):
            q = R + np.einsum("aso,aso->sa", p_o, u)
            u = np.einsum("apos,sb->apob", bel, q).max(3)
        q = R + np.einsum("aso,aso->sa", p_o, u)
        return np.einsum("so,sa->oa", first, q).max(1).sum()
    # lag 2: information is (s0, a0, o1, a1, o2); joint over (s1, s2)
    J = np.einsum("aixo,bxyp->iaobpxy", step, step)
    J = J / np.maximum(J.sum((5, 6), keepdims=True), 1e-300)
    u = np.zeros((nS, 2, nO, 2, nO))
    for _ in range(max(H - 2, 0)):
        go = np.einsum("cyq,xbpcq->xybpc", p_o, u)  # continuation given s1, s2, a1, o2, new action
        u = (np.einsum("iaobpxy,yc->iaobpc", J, R) + np.einsum("iaobpxy,xybpc->iaobpc", J, go)).max(5)
    go = np.einsum("byp,xaobp->xyaob", p_o, u)      # step 1: s0 = x, s1 = y
    joint = np.einsum("xw,axyo->xywao", first, step)
    u1 = (np.einsum("xywao,yb->waob", joint, R) + np.einsum("xywao,xyaob->waob", joint, go)).max(3)
    return (np.einsum("xw,xa->wa", first, R) + u1.sum(2)).max(1).sum()
