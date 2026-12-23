"""One-step alert problems with finitely many states, where every value is known exactly.

A state is a pair (score bin i, hidden feature j) with probability p[i, j] and attack
probability eta[i, j]. Alerting instead of staying silent earns a*Y - b, so the expected
advantage of alerting in a state is a*eta - b. Values are relative to never alerting.
"""
from dataclasses import dataclass

import numpy as np

A, B = 6.5, 1.5  # correct alert +2, missed attack -3, correct silence +1, false alert -0.5


@dataclass
class OneStep:
    p: np.ndarray
    eta: np.ndarray
    a: float = A
    b: float = B

    def truth(self):
        gain = self.p * (self.a * self.eta - self.b)
        by_score = gain.sum(1)
        # alert on bins >= t, for t = 0..m (t = m means never alert)
        tails = np.append(np.cumsum(by_score[::-1])[::-1], 0.0)
        v_t = tails.max()
        v_s = np.maximum(by_score, 0).sum()
        v_f = np.maximum(gain, 0).sum()
        v_c = (self.a - self.b) * (self.p * self.eta).sum()
        return dict(threshold=v_t, score=v_s, rich=v_f, clairvoyant=v_c,
                    shape_gap=v_s - v_t, info_gap=v_f - v_s, headroom=v_f - v_t)

    def sample(self, n, rng):
        k = rng.choice(self.p.size, size=n, p=self.p.ravel())
        i, j = np.unravel_index(k, self.p.shape)
        y = (rng.random(n) < self.eta[i, j]).astype(int)
        return i, j, y


def make(kind, target, rng, m=12, k=6):
    """Random problem whose headroom equals `target` exactly.

    kind: 'shape'  - headroom only from the shape of the rule on the score
          'info'   - headroom only from the hidden feature
          'both'   - some of each
          'harmless' - hidden feature changes P(attack) but never the best action (gap 0)
    """
    p = np.outer(rng.dirichlet(np.full(m, 5.0)), rng.dirichlet(np.full(k, 5.0)))
    cut = B / A
    x = np.linspace(-1, 1, m)[:, None]
    base = cut + np.where(x > rng.uniform(-0.3, 0.3), 1, -1) * rng.uniform(0.1, 0.2, (m, 1))
    base = np.sort(base, axis=0).repeat(k, 1)
    if kind == "harmless":
        wiggle = rng.uniform(-0.08, 0.08, (m, k))
        wiggle -= (wiggle * p).sum(1, keepdims=True) / p.sum(1, keepdims=True)
        eta = base + np.clip(wiggle, -0.099, 0.099)
        return OneStep(p, np.clip(eta, 0, 1))

    # directions that create headroom when scaled up
    shape_dir = np.zeros((m, k))
    if kind in ("shape", "both"):
        # a low-score band that hides attacks
        lo = np.flatnonzero(base[:, 0] < cut)
        band = lo[: max(1, len(lo) // 2)]
        shape_dir[band] = 1.0
    info_dir = np.zeros((m, k))
    if kind in ("info", "both"):
        sign = np.where(rng.permutation(k) < k // 2, 1.0, -1.0)[None, :].repeat(m, 0)
        sign -= (sign * p).sum(1, keepdims=True) / p.sum(1, keepdims=True)
        info_dir = sign

    def problem(c):
        return OneStep(p, np.clip(base + c * (shape_dir + info_dir), 0, 1))

    lo, hi = 0.0, 1.0
    if problem(hi).truth()["headroom"] < target:
        return None
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if problem(mid).truth()["headroom"] >= target else (mid, hi)
    return problem(hi)
