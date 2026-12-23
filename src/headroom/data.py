"""Load public flow datasets into one format: numeric features, label, attack name, time, block."""
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

# identifiers and capture artefacts that would let a model recognise the testbed
DROP = ["id", "Flow ID", "Src IP", "Src Port", "Dst IP", "Dst Port", "Timestamp", "Label",
        "Attempted Category"]
DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday"]


def cicids2017(root="data/cicids2017", minutes=5):
    """Corrected CICIDS2017 (Liu et al., CNS 2022). 'Attempted' flows count as benign, as its
    authors recommend. Returns one frame; feature columns are listed in frame.attrs['features']."""
    cache = Path(root) / "flows.parquet"
    if not cache.exists():
        parts = []
        with zipfile.ZipFile(Path(root) / "CICIDS2017_improved.zip") as z:
            for day in DAYS:
                d = pd.read_csv(z.open(f"{day}.csv"), low_memory=False)
                x = d.drop(columns=DROP).apply(pd.to_numeric, errors="coerce")
                x = x.replace([np.inf, -np.inf], np.nan).astype("float32")
                lab = d["Label"].str.strip()
                bad = lab.eq("BENIGN") | lab.str.endswith("- Attempted")
                x["y"] = (~bad).astype("int8")
                x["attack"] = lab.where(~bad, "")
                x["time"] = pd.to_datetime(d["Timestamp"])
                x["day"] = day
                parts.append(x)
        pd.concat(parts, ignore_index=True).to_parquet(cache)
    d = pd.read_parquet(cache)
    d["block"] = d["time"].dt.floor(f"{minutes}min").astype("int64")
    d.attrs["features"] = [c for c in d.columns if c not in ("y", "attack", "time", "day", "block")]
    return d


CTU_COLS = ["StartTime", "Dur", "Proto", "Dir", "State", "sTos", "dTos", "TotPkts", "TotBytes", "SrcBytes", "Label"]
PROTOS = ["tcp", "udp", "icmp", "arp", "rtp", "rtcp"]


def ctu13(capture, root="data/ctu13", minutes=5):
    """One CTU-13 capture: (features, names, label, block, wide block). No addresses, ports or times as features."""
    d = pd.read_csv(Path(root) / f"{capture}.binetflow.gz", usecols=CTU_COLS, low_memory=False)
    dur, pk, by, src = (d[c].astype("float32").fillna(0) for c in ("Dur", "TotPkts", "TotBytes", "SrcBytes"))
    state, way = d.State.fillna("").astype(str), d.Dir.fillna("").astype(str)
    first, second = state.str.split("_").str[0], state.str.split("_").str[1].fillna("")
    f = {"dur": dur, "pkts": pk, "bytes": by, "src_bytes": src, "src_share": src / by.clip(lower=1),
         "bytes_per_pkt": by / pk.clip(lower=1), "pkts_per_s": pk / dur.clip(lower=1e-3),
         "bytes_per_s": by / dur.clip(lower=1e-3), "stos": d.sTos.fillna(-1), "dtos": d.dTos.fillna(-1)}
    f |= {f"proto_{p}": d.Proto.eq(p) for p in PROTOS}
    f |= {"to_dst": way.str.contains(">"), "to_src": way.str.contains("<"), "dir_unsure": way.str.contains(r"\?")}
    f |= {f"{side}_{k}": s.str.contains(k, regex=False) for side, s in (("src", first), ("dst", second)) for k in "FSRPA"}
    f |= {f"state_{k}": state.eq(k) for k in ("CON", "INT", "URP", "ECO", "URHPRO")}
    X = np.column_stack([np.asarray(v, "float32") for v in f.values()])
    t = pd.to_datetime(d.StartTime)
    blk = lambda m: t.dt.floor(f"{m}min").astype("int64").to_numpy()
    return X, list(f), d.Label.str.contains("Botnet").to_numpy().astype(int), blk(minutes), blk(15)
