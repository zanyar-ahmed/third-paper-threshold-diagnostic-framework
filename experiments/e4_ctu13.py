"""E4: verdicts on one CTU-13 capture, all models trained on other captures. Rules: E4_PROTOCOL.
Usage: e4_ctu13.py <capture>. Captures 44 and 54 are the confirmation run; any other is a dry run."""
import sys, warnings
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as Trees, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer
sys.path[:0] = ["src", "experiments"]
from e2_static import best_cut
from headroom.clustered import clustered_verdict, gain_interval
from headroom.data import ctu13
from headroom.verdict import verdict
warnings.filterwarnings("ignore")
DET, FIT, SEED, PER = (42, 45, 47, 50, 53), (43, 46, 48, 49, 51, 52), 0, 40_000


def pool(caps, r):
    """Equal random samples per capture, so long captures do not dominate; attack share kept within each."""
    Xs, ys = [], []
    for c in caps:
        X, _, y, *_ = ctu13(c)
        i = r.choice(len(y), min(PER, len(y)), replace=False); Xs.append(X[i]); ys.append(y[i])
    return np.concatenate(Xs), np.concatenate(ys)


def main(target):
    r = np.random.default_rng(SEED)
    Xd, yd = pool([c for c in DET if c != target], r); Xf, yf = pool([c for c in FIT if c != target], r)
    sc = lambda: QuantileTransformer(output_distribution="normal", subsample=20000, random_state=SEED)
    iso = IsolationForest(n_estimators=100, random_state=SEED).fit(Xd[yd == 0])
    lr = make_pipeline(sc(), LogisticRegression(max_iter=300)).fit(Xd, yd)
    X, names, y, b5, b15 = ctu13(target)

    def chunked(fn, Z):  # keeps memory low and uses three threads
        parts = [Z[i:i + 250_000] for i in range(0, len(Z), 250_000)]
        with ThreadPoolExecutor(3) as ex:
            return np.concatenate(list(ex.map(fn, parts)))
    blocks = np.unique(b5); first = b5 < blocks[len(blocks) // 2]
    rows = []
    for sname, fn in (("iforest", lambda Z: -iso.score_samples(Z)), ("logistic", lr.decision_function)):
        sf, s = chunked(fn, Xf), chunked(fn, X)
        A, T = np.c_[Xf, sf], np.c_[X, s].astype("float32")
        models = dict(multicut=Trees(random_state=SEED).fit(sf[:, None], yf),
                      linear=make_pipeline(sc(), LogisticRegression(max_iter=300)).fit(A, yf),
                      trees=Trees(random_state=SEED).fit(A, yf),
                      mlp=make_pipeline(sc(), MLPClassifier((64, 32), early_stopping=True, max_iter=40, random_state=SEED)).fit(A, yf))
        prob = {k: chunked(lambda Z, m=m: m.predict_proba(Z)[:, 1], s[:, None] if k == "multicut" else T) for k, m in models.items()}
        for M in (10, 100, 1000):
            a, b = M + 1.0, 1.0
            cut = best_cut(sf, a * yf - b)
            for way, dg in (("early->late", first), ("late->early", ~first)):
                ts = ~dg; rule = {k: p > b / a for k, p in prob.items()}
                gain = lambda k, m, c: gain_interval((a * y[m] - b) * (rule[k][m].astype(float) - (s[m] >= c)), b5[m])[:2]
                diag = {k: gain(k, dg, cut)[0] for k in rule}; top = max(diag, key=diag.get)
                tcut = best_cut(s[ts], a * y[ts] - b)
                (t_frozen, se_frozen), (t_best, se_best) = gain(top, ts, cut), gain(top, ts, tcut)
                al = [v[dg] for v in rule.values()]
                for mult in (0.5, 1, 2):
                    delta = 0.001 * M * mult
                    nv = verdict(s[dg], y[dg], al, cut, delta, a, b)
                    for mins, bk in ((5, b5), (15, b15)):
                        g = clustered_verdict(s[dg], y[dg], al, cut, delta, a, b, bk[dg])
                        u = clustered_verdict(s[dg], y[dg], al, cut, delta, a, b, bk[dg], min_effective=0)
                        rows.append(dict(capture=target, way=way, score=sname, auc=roc_auc_score(y[dg], s[dg]), M=M, mult=mult, delta=delta,
                            minutes=mins, attack_share=y[dg].mean(), test_attack_share=y[ts].mean(), naive=nv["verdict"], unguarded=u["verdict"],
                            guarded=g["verdict"], naive_lower=nv["lower"], naive_upper=nv["upper"], **{k: g[k] for k in
                            ("lower", "upper", "blocks", "effective_upper", "effective_lower")}, best=top, **{f"diag_{k}": v for k, v in diag.items()},
                            test_over_frozen=t_frozen, se_frozen=se_frozen, test_over_best_cut=t_best, se_best_cut=se_best))
    tag = "e4_ctu13" if target in (44, 54) else "dryrun_ctu13"
    pd.DataFrame(rows).to_csv(f"results/{tag}_{target}.csv", index=False)


if __name__ == "__main__":
    main(int(sys.argv[1]))
