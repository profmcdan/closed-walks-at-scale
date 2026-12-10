"""Two measurements behind the paper's discussion, from the prepared data:

  results/hubs.json        degree of the busiest accounts before and after pruning, and the ratio of the
                           sums of squared degrees (a bound on the cost of the first sparse product)
  results/membership.json  membership of a strongly connected component of more than one node used as a
                           score: share of cycle and licit test accounts that are members, and its
                           cycle-account AUC, on the binary and on the decayed test graph

    .venv/bin/python -I scripts/extras.py            # needs scripts/walks.py --prepare <NAME> first
"""
import json
import os
import sys

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import walks as W  # noqa: E402

RES = os.path.join(W.ROOT, "results")
NAMES = ["HI-Small", "LI-Small", "HI-Medium", "LI-Medium"]

hubs, memb = {}, {}
for n in NAMES:
    z = W.load(n)
    N = len(z["accounts"])
    m = z["src"] != z["dst"]
    A = sp.csr_matrix((np.ones(m.sum()), (z["src"][m], z["dst"][m])), shape=(N, N))
    A.data[:] = 1
    _, comp = connected_components(A, directed=True, connection="strong")
    C = A.tocoo()
    k = comp[C.row] == comp[C.col]
    deg = np.bincount(C.row, minlength=N) + np.bincount(C.col, minlength=N)
    degc = np.bincount(C.row[k], minlength=N) + np.bincount(C.col[k], minlength=N)
    top = int(np.argmax(deg))
    hubs[n] = {"max_deg": int(deg.max()), "max_deg_pruned": int(degc.max()), "top1_deg": int(deg[top]),
               "top1_kept": int(degc[top]),
               "sumsq_ratio": float((deg.astype(float) ** 2).sum() / (degc.astype(float) ** 2).sum())}
    print(n, hubs[n])

    lab = W.labels(n)
    for kind in ("bin", "dec"):
        A = W.graph(z, lab, "test", kind)
        _, c = connected_components(A, directed=True, connection="strong")
        mem = (np.bincount(c)[c] > 1).astype(float)
        s = mem[lab["test_nodes"]]
        cyc, lic = lab["test_cyc"], lab["test_y"] == 0
        auc = roc_auc_score(np.r_[np.ones(cyc.sum()), np.zeros(lic.sum())], np.r_[s[cyc], s[lic]])
        memb[f"{n}|{kind}"] = {"auc_cycle": float(auc), "cyc_in": float(s[cyc].mean()), "lic_in": float(s[lic].mean())}
        print(n, kind, memb[f"{n}|{kind}"])

json.dump(hubs, open(os.path.join(RES, "hubs.json"), "w"), indent=1)
json.dump(memb, open(os.path.join(RES, "membership.json"), "w"), indent=1)
