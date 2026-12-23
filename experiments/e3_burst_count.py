"""E3. How many separate attack bursts does CTU-13 hold? Uses times and labels only."""
import sys
from concurrent.futures import ProcessPoolExecutor
import pandas as pd


def one(i):
    d = pd.read_csv(f"data/ctu13/{i}.binetflow.gz", usecols=["StartTime", "Label"])
    t = pd.to_datetime(d.StartTime); y = d.Label.str.contains("Botnet")
    return i, len(d), int(y.sum()), t.min(), t.max(), {m: t[y].dt.floor(f"{m}min").value_counts() for m in (5, 15)}, \
        {m: t.dt.floor(f"{m}min").nunique() for m in (5, 15)}


eff = lambda c: float(c.sum() ** 2 / (c**2).sum())
if __name__ == "__main__":
    with ProcessPoolExecutor(2) as ex:
        out = list(ex.map(one, range(42, 55)))
    rows = [dict(capture=i, flows=n, attack=a, hours=(t1 - t0).total_seconds() / 3600,
                 **{f"{k}_{m}": v for m in (5, 15) for k, v in (("blocks", b[m]), ("attack_blocks", len(c[m])), ("effective", eff(c[m])))})
            for i, n, a, t0, t1, c, b in out]
    r = pd.DataFrame(rows); r.to_csv("results/e3_ctu13_bursts.csv", index=False)
    print(r.round(1).to_string(index=False)); print("flows", r.flows.sum(), "attack", r.attack.sum())
    for m in (5, 15):
        print(f"{m} min: pooled effective attack blocks", round(eff(pd.concat([o[5][m] for o in out])), 1), "of", r[f"attack_blocks_{m}"].sum())
    print("captures as unit:", round(eff(r.attack), 1), "of", len(r))
