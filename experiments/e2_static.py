"""E2 development run: threshold against richer supervised rules on corrected CICIDS2017.
Usage: e2_static.py <protocol: mixed|shift> <split seed>. One process per split."""
import sys, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as Trees, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import QuantileTransformer
sys.path.insert(0, "src")
from headroom.clustered import clustered_verdict
from headroom.data import cicids2017
from headroom.verdict import verdict
warnings.filterwarnings("ignore")
TRAIN = 60_000


def best_cut(s, g):
    o = np.argsort(s, kind="stable"); s, g = s[o], g[o]
    starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    tail = np.cumsum(g[::-1])[::-1][starts]
    return s[starts][tail.argmax()] if tail.max() > 0 else np.inf


def main(protocol, seed):
    d = cicids2017(); feats = d.attrs["features"]; r = np.random.default_rng(seed)
    X = np.nan_to_num(d[feats].to_numpy("float32")); y = d.y.to_numpy(); blk = d.block.to_numpy()
    day = d.day.to_numpy(); wide = d.time.dt.floor("15min").astype("int64").to_numpy()
    part = np.full(len(d), "", dtype=object)
    groups = ([(["tuesday", "wednesday", "thursday", "friday"], ["det", "fit", "diag", "test"])] if protocol == "mixed"
              else [(["tuesday", "wednesday"], ["det", "fit"]), (["thursday", "friday"], ["diag", "test"])])
    for days, names in groups:
        m = np.isin(day, days); b = np.unique(blk[m])
        lab = dict(zip(r.permutation(b), np.array(names, object)[np.arange(len(b)) % len(names)]))
        part[m] = [lab[k] for k in blk[m]]
    ix = {p: np.flatnonzero(part == p) for p in ("det", "fit", "diag", "test")}
    sub = lambda i, n=TRAIN: r.choice(i, min(n, len(i)), replace=False)
    scale = lambda: QuantileTransformer(output_distribution="normal", subsample=20000, random_state=seed)
    mon = sub(np.flatnonzero(day == "monday")); dt = sub(ix["det"])
    iso = IsolationForest(n_estimators=200, random_state=seed).fit(X[mon])
    lr = make_pipeline(scale(), LogisticRegression(max_iter=300)).fit(X[dt], y[dt])
    use = np.concatenate([ix[p] for p in ("fit", "diag", "test")]); pos = {p: None for p in ix}
    scores = {"iforest": np.full(len(y), np.nan), "logistic": np.full(len(y), np.nan)}
    scores["iforest"][use] = -iso.score_samples(X[use]); scores["logistic"][use] = lr.decision_function(X[use])
    rows = []
    for sname, s in scores.items():
        ft = sub(ix["fit"]); XS = np.c_[X, s]
        models = dict(multicut=Trees(random_state=seed).fit(s[ft, None], y[ft]),
                      linear=make_pipeline(scale(), LogisticRegression(max_iter=300)).fit(XS[ft], y[ft]),
                      trees=Trees(random_state=seed).fit(XS[ft], y[ft]),
                      mlp=make_pipeline(scale(), MLPClassifier((64, 32), early_stopping=True, max_iter=40,
                                                                random_state=seed)).fit(XS[ft], y[ft]))
        prob = {p: {k: m.predict_proba(s[ix[p], None] if k == "multicut" else XS[ix[p]])[:, 1]
                    for k, m in models.items()} for p in ("diag", "test")}
        for M in (1, 10, 100):
            a, b = M + 1.0, 1.0
            cut = best_cut(s[ix["fit"]], a * y[ix["fit"]] - b)
            yd, sd, bd = y[ix["diag"]], s[ix["diag"]], blk[ix["diag"]]
            alerts = {k: (p > b / a) for k, p in prob["diag"].items()}
            gd = a * yd - b
            gain = {k: float((gd * (v.astype(float) - (sd >= cut))).mean()) for k, v in alerts.items()}
            top = max(gain, key=gain.get)
            yt, st = y[ix["test"]], s[ix["test"]]; gt = a * yt - b
            tgain = {k: float((gt * ((p > b / a).astype(float) - (st >= cut))).mean()) for k, p in prob["test"].items()}
            for delta in (0.01, 0.05, 0.10):
                nv = verdict(sd, yd, list(alerts.values()), cut, delta, a, b)
                for mins in (5, 15):
                    cv = clustered_verdict(sd, yd, list(alerts.values()), cut, delta, a, b, wide[ix["diag"]] if mins == 15 else bd)
                    rows.append(dict(protocol=protocol, seed=seed, score=sname, auc=roc_auc_score(yd, sd), M=M, delta=delta,
                        minutes=mins, prevalence=yd.mean(), naive=nv["verdict"], naive_lower=nv["lower"], naive_upper=nv["upper"],
                        burst=cv["verdict"], **{k: cv[k] for k in ("lower", "upper", "blocks", "effective_upper", "effective_lower")},
                        best=top, **{f"diag_{k}": v for k, v in gain.items()}, **{f"test_{k}": v for k, v in tgain.items()}, test_best=tgain[top]))
    pd.DataFrame(rows).to_csv(f"results/e2_dev_{protocol}_{seed}.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
