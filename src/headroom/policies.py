"""Simple rules fitted on the fitting split of a finite one-step problem."""
import numpy as np


def best_cut(score, y, a, b):
    """Threshold with the largest empirical reward (inf means never alert)."""
    vals = np.unique(score)
    g = a * y - b
    gains = np.array([g[score >= v].sum() for v in vals])
    return vals[gains.argmax()] if gains.max() > 0 else np.inf


def table_rule(keys, y, size, a, b):
    """Alert in cells whose empirical reward from alerting is positive."""
    tot = np.bincount(keys, weights=a * y - b, minlength=size)
    return (tot > 0).astype(int)


def fit_library(i, j, y, shape, a, b):
    m, k = shape
    by_score = table_rule(i, y, m, a, b)
    by_state = table_rule(i * k + j, y, m * k, a, b)
    by_hidden = table_rule(j, y, k, a, b)
    return dict(
        multicut=lambda i, j: by_score[i],
        rich=lambda i, j: by_state[i * k + j],
        hidden_only=lambda i, j: by_hidden[j],
    )
