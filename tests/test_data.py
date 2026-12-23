import gzip
import numpy as np
from headroom.data import ctu13


def test_ctu13_loader(tmp_path):
    head = "StartTime,Dur,Proto,SrcAddr,Sport,Dir,DstAddr,Dport,State,sTos,dTos,TotPkts,TotBytes,SrcBytes,Label\n"
    rows = ("2011/08/10 09:46:59.6,2.0,tcp,1.1.1.1,10,   ->,2.2.2.2,80,SRPA_FSPA,0,0,4,400,100,flow=From-Botnet-V42-TCP\n"
            "2011/08/10 09:52:00.0,0,udp,1.1.1.1,10,  <->,2.2.2.2,53,CON,0,,2,200,50,flow=Background-UDP\n")
    with gzip.open(tmp_path / "1.binetflow.gz", "wt") as f:
        f.write(head + rows)
    X, names, y, b5, b15 = ctu13(1, tmp_path)
    v = lambda i, k: X[i, names.index(k)]
    assert y.tolist() == [1, 0] and b5[0] != b5[1] and np.isfinite(X).all()
    assert v(0, "bytes_per_pkt") == 100 and v(0, "src_share") == 0.25 and v(0, "proto_tcp") == 1
    assert v(0, "src_R") == 1 and v(0, "dst_R") == 0 and v(0, "dst_F") == 1 and v(1, "state_CON") == 1
    assert not any(k.lower() in ("sport", "dport", "srcaddr", "dstaddr", "starttime", "label") for k in names)
