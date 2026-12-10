"""Computing closed-walk features at scale: exact versus approximate.

Closed-walk features are the diagonals (A^L)_ii, L = 2..L_max, of the account graph of the
AMLworld transactions (Altman et al., 2023). This script measures how long they take, how much
memory they need, and how accurate cheaper methods are, on HI/LI-Small and HI/LI-Medium.

Methods (all return an (N, L_max - 1) array, columns L = 2..L_max):
  exact_full   split powers on the whole graph: diag(A^a A^b) = rowsum(A^a o (A^b)^T), a+b = L
  exact_scc    the same on the graph that keeps only edges inside a strongly connected component
               (a closed walk never leaves the component of its start), compacted to the
               accounts that lie in a non-trivial component; exact
  hutch        stochastic diagonal estimator (Bekas et al., 2007) with s Rademacher probes,
               on the whole graph ("full") or on the pruned graph of exact_scc ("scc")
  probe        random colour probing with s colours: est_i = sum_{j: c(j)=c(i)} (A^L)_ij, an
               upper bound on (A^L)_ii for a non-negative A; "full" or "scc" as above

Graphs: "bin" = binary adjacency of every transfer observed so far (self-transfers removed);
        "dec" = time-decayed adjacency, weights exp(-(t_now - t)/tau), tau = 72 h, edges
        older than 5 tau dropped.
Snapshots: train = transfers before the 60% quantile cut, test = every transfer (the protocol
of earlier AMLworld evaluations: accounts scored are those active in the window).

Usage:
  python -I scripts/walks.py --prepare NAME
  python -I scripts/walks.py --run NAME GRAPH LMAX METHOD VARIANT S SEED
  python -I scripts/walks.py --incremental NAME
  python -I scripts/walks.py --all [--names ...] [--jobs 2]
"""
import argparse
import hashlib
import json
import os
import resource
import subprocess
import sys
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = os.path.join(ROOT, "results")
CACHE = os.path.join(ROOT, "data", "ibm_aml_proc")       # written by scripts/prepare.py
PATTERNS = ["CYCLE", "FAN-IN", "FAN-OUT", "GATHER-SCATTER", "SCATTER-GATHER",
            "STACK", "BIPARTITE", "RANDOM"]


def load(name):
    z = np.load(os.path.join(CACHE, f"{name}.npz"))
    return {k: z[k] for k in z.files}


def cuts(z, q=(0.6, 0.8)):
    """Temporal split at the 60% and 80% quantiles of the transaction count."""
    t = z["t"]
    return [int(t[int(qq * len(t))]) for qq in q]


def decayed_adjacency(src, dst, t_commit, t, N, tau_h, keep_h=None):
    """Weights exp(-(t - t_e)/tau) of the transfers before t; older than keep_h dropped."""
    keep_h = keep_h if keep_h is not None else 5.0 * tau_h
    m = (t_commit <= t) & (t_commit > t - keep_h) & (src != dst)
    w = np.exp(-(t - t_commit[m]) / tau_h)
    return sp.csr_matrix((w, (src[m], dst[m])), shape=(N, N))


def closed_walk_diagonals(A, L_max=6):
    """(A^L)_ii for L = 2..L_max: diag(A^a A^b) = rowsum(A^a o (A^b)^T), a = ceil(L/2)."""
    P = {1: A}
    AT = {1: A.T.tocsr()}
    half = (L_max + 1) // 2
    for k in range(2, half + 1):
        P[k] = (P[k - 1] @ A).tocsr()
        AT[k] = P[k].T.tocsr()
    cols = []
    for L in range(2, L_max + 1):
        a = (L + 1) // 2
        b = L - a
        cols.append(np.asarray(P[a].multiply(AT[b]).sum(axis=1)).ravel())
    return np.vstack(cols).T
TAU_H = 72.0
CYC = PATTERNS.index("CYCLE")
CHUNK = 32


def rss_gb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1e9 if sys.platform == "darwin" else r / 1e6


# ------------------------------------------------------------------ data
def prepare(name):
    """Labels of the train and test snapshots, cached next to the processed data."""
    z = load(name)
    t1, t2 = cuts(z)
    N = len(z["accounts"])
    out = {"N": N, "t1": t1, "t2": t2, "t_end": int(z["t"].max())}
    for split, lo, hi, end in (("train", 0, t1, False), ("test", t2, out["t_end"], True)):
        t = z["t"]
        n_obs = np.searchsorted(t, hi, side="right" if end else "left")
        n_lo = np.searchsorted(t, lo, side="left")
        ws, wd, wy = z["src"][n_lo:n_obs], z["dst"][n_lo:n_obs], z["y"][n_lo:n_obs]
        active = np.zeros(N, bool); active[ws] = True; active[wd] = True
        y = np.zeros(N, np.int8); y[ws[wy == 1]] = 1; y[wd[wy == 1]] = 1
        pt = z["p_t"]
        pm = (pt >= lo) & ((pt <= hi) if end else (pt < hi))
        cyc = np.zeros(N, bool)
        sel = pm & (z["p_type"] == CYC)
        cyc[z["p_src"][sel]] = True; cyc[z["p_dst"][sel]] = True
        nodes = np.where(active)[0]
        out[f"{split}_nodes"] = nodes
        out[f"{split}_y"] = y[nodes]
        out[f"{split}_cyc"] = cyc[nodes]
        out[f"{split}_nobs"] = int(n_obs)
    np.savez(os.path.join(CACHE, f"labels_{name}.npz"), **out)
    print(name, {k: v for k, v in out.items() if np.ndim(v) == 0},
          "test active", len(out["test_nodes"]), "illicit", int(out["test_y"].sum()),
          "cycle", int(out["test_cyc"].sum()))


def labels(name):
    z = np.load(os.path.join(CACHE, f"labels_{name}.npz"))
    return {k: z[k] for k in z.files}


def graph(z, lab, split, kind):
    n_obs = int(lab[f"{split}_nobs"])
    src, dst, t = z["src"][:n_obs], z["dst"][:n_obs], z["t"][:n_obs]
    N = int(lab["N"])
    t_now = int(lab["t1"]) if split == "train" else int(lab["t_end"])
    if kind == "bin":
        m = src != dst
        A = sp.csr_matrix((np.ones(int(m.sum())), (src[m], dst[m])), shape=(N, N))
        A.data[:] = 1.0
        return A
    return decayed_adjacency(src, dst, t / 60.0, t_now / 60.0, N, TAU_H)


# ------------------------------------------------------------------ methods
def scc_block(A):
    """Intra-component edges only, compacted to accounts in a non-trivial component."""
    _, lab = connected_components(A, directed=True, connection="strong")
    C = A.tocoo()
    m = lab[C.row] == lab[C.col]
    keep = np.unique(np.concatenate([C.row[m], C.col[m]]))
    pos = np.full(A.shape[0], -1, np.int64)
    pos[keep] = np.arange(len(keep))
    B = sp.csr_matrix((C.data[m], (pos[C.row[m]], pos[C.col[m]])), shape=(len(keep), len(keep)))
    return B, keep


def exact_full(A, L, **_):
    return closed_walk_diagonals(A, L)


def exact_scc(A, L, **_):
    B, keep = scc_block(A)
    d = np.zeros((A.shape[0], L - 1))
    if len(keep):
        d[keep] = closed_walk_diagonals(B, L)
    return d


def _reduce(A, variant):
    if variant == "scc":
        return scc_block(A)
    return A.tocsr(), None


def _expand(est, keep, N):
    if keep is None:
        return est
    d = np.zeros((N, est.shape[1]))
    d[keep] = est
    return d


def hutch(A, L, s, seed, variant):
    B, keep = _reduce(A, variant)
    n = B.shape[0]
    rng = np.random.default_rng(seed)
    acc = np.zeros((n, L - 1))
    for c0 in range(0, s, CHUNK):
        k = min(CHUNK, s - c0)
        V = rng.integers(0, 2, size=(n, k)).astype(np.float64) * 2.0 - 1.0
        W = V
        for p in range(1, L + 1):
            W = B @ W
            if p >= 2:
                acc[:, p - 2] += np.einsum("ij,ij->i", V, W)
    return _expand(acc / s, keep, A.shape[0])


def probe(A, L, s, seed, variant):
    B, keep = _reduce(A, variant)
    n = B.shape[0]
    rng = np.random.default_rng(seed)
    col = rng.integers(0, s, size=n)
    est = np.zeros((n, L - 1))
    for c0 in range(0, s, CHUNK):
        k = min(CHUNK, s - c0)
        idx = np.where((col >= c0) & (col < c0 + k))[0]
        if not len(idx):
            continue
        Z = sp.csr_matrix((np.ones(len(idx)), (idx, col[idx] - c0)), shape=(n, k))
        W = B @ Z.toarray()
        for p in range(2, L + 1):
            W = B @ W
            est[idx, p - 2] = W[idx, col[idx] - c0]
    return _expand(est, keep, A.shape[0])


METHODS = {"exact_full": exact_full, "exact_scc": exact_scc, "hutch": hutch, "probe": probe}


# ------------------------------------------------------------------ evaluation
def monitor(d):
    w = np.array([2.0 ** -L for L in range(2, d.shape[1] + 2)])
    return d @ w


def downstream(m_tr, m_te, lab):
    """CYCLE and overall detection by the training-free monitor; 1%-FPR threshold from training."""
    lic_tr = lab["train_y"] == 0
    thr = np.quantile(m_tr[lab["train_nodes"]][lic_tr], 0.99)
    s = m_te[lab["test_nodes"]]
    y, cyc = lab["test_y"], lab["test_cyc"]
    lic = y == 0
    sc = np.r_[s[cyc], s[lic]]
    yc = np.r_[np.ones(cyc.sum()), np.zeros(lic.sum())]
    return {"thr": float(thr),
            "auc_cycle": float(roc_auc_score(yc, sc)),
            "auc_all": float(roc_auc_score(y, s)),
            "rec1_cycle": float((s[cyc] > thr).mean()),
            "rec1_all": float((s[y == 1] > thr).mean()),
            "fpr_test": float((s[lic] > thr).mean())}


def accuracy(est, ref):
    """Agreement of an estimate with the exact diagonals."""
    out = {}
    for j in range(ref.shape[1]):
        L = j + 2
        r, e = ref[:, j], est[:, j]
        pos = r > 0
        rel = np.abs(e[pos] - r[pos]) / r[pos] if pos.any() else np.array([0.0])
        flag = e > 0.5 * (r[pos].min() if pos.any() else 1.0)
        out[f"L{L}"] = {"n_pos": int(pos.sum()), "rel_med": float(np.median(rel)),
                        "rel_p90": float(np.quantile(rel, 0.9)),
                        "flag_recall": float(flag[pos].mean()) if pos.any() else 1.0,
                        "flag_false": int((flag & ~pos).sum()),
                        "neg": int((e < 0).sum())}
    return out


def ref_path(name, kind, L, split):
    return os.path.join(CACHE, f"ref_{name}_{kind}_L{L}_{split}.npz")


def save_ref(path, d):
    rows = np.where(d.any(1))[0]
    np.savez(path, rows=rows, vals=d[rows], N=d.shape[0])


def load_ref(path):
    z = np.load(path)
    d = np.zeros((int(z["N"]), z["vals"].shape[1] if z["vals"].ndim == 2 else 1))
    d[z["rows"]] = z["vals"]
    return d


def run(name, kind, L, method, variant, s, seed):
    z = load(name)
    lab = labels(name)
    res = {"name": name, "graph": kind, "L": L, "method": method, "variant": variant,
           "s": s, "seed": seed}
    diags, times = {}, {}
    rss0 = rss_gb()
    for split in ("train", "test"):
        A = graph(z, lab, split, kind)
        if split == "test":
            res["N"], res["nnz"] = int(A.shape[0]), int(A.nnz)
            B, keep = scc_block(A)
            res["n_scc"], res["nnz_scc"] = int(len(keep)), int(B.nnz)
            del B
        t0 = time.perf_counter()
        diags[split] = METHODS[method](A, L, s=s, seed=seed, variant=variant)
        times[split] = time.perf_counter() - t0
    res["time_test_s"] = times["test"]
    res["time_train_s"] = times["train"]
    res["rss_before_gb"] = rss0
    res["rss_peak_gb"] = rss_gb()
    if method == "exact_scc":                       # the exact reference
        for split in ("train", "test"):
            save_ref(ref_path(name, kind, L, split), diags[split])
    ref = {sp_: load_ref(ref_path(name, kind, L, sp_)) for sp_ in ("train", "test")}
    res["accuracy"] = accuracy(diags["test"], ref["test"])
    if method == "exact_full":
        res["max_abs_diff_vs_scc"] = float(max(np.abs(diags[k] - ref[k]).max() for k in ref))
    m_tr, m_te = monitor(diags["train"]), monitor(diags["test"])
    r_te = monitor(ref["test"])
    nodes = lab["test_nodes"]
    res["spearman_monitor"] = float(spearmanr(m_te[nodes], r_te[nodes]).statistic)
    res["downstream"] = downstream(m_tr, m_te, lab)
    os.makedirs(os.path.join(OUT, "runs"), exist_ok=True)
    tag = f"{name}_{kind}_L{L}_{method}_{variant}_s{s}_seed{seed}"
    with open(os.path.join(OUT, "runs", tag + ".json"), "w") as f:
        json.dump(res, f, indent=1)
    print(tag, f"{times['test']:.2f}s", f"peak {res['rss_peak_gb']:.2f} GB",
          "auc_cycle %.3f rec1 %.3f" % (res["downstream"]["auc_cycle"], res["downstream"]["rec1_cycle"]))


# ------------------------------------------------------------------ streaming
def scc_keys(A):
    """Non-trivial components, each keyed by its account set and its number of internal edges."""
    _, lab = connected_components(A, directed=True, connection="strong")
    C = A.tocoo()
    m = lab[C.row] == lab[C.col]
    n_int = np.bincount(lab[C.row[m]], minlength=lab.max() + 1)
    size = np.bincount(lab)
    order = np.argsort(lab, kind="stable")
    bounds = np.r_[0, np.cumsum(size)]
    comps = {}
    for c in np.where(size > 1)[0]:
        nodes = order[bounds[c]:bounds[c + 1]]
        key = hashlib.blake2b(nodes.tobytes(), digest_size=16).hexdigest() + f":{n_int[c]}"
        comps[key] = nodes
    return comps


def incremental(name, Ls=(6, 12), step_h=1, full_every=24):
    """Hourly refresh over the test window: full recompute vs component-wise recompute with reuse."""
    z = load(name)
    lab = labels(name)
    N = int(lab["N"])
    m = z["src"] != z["dst"]
    src, dst, t = z["src"][m], z["dst"][m], z["t"][m]
    t2, t_end = int(lab["t2"]), int(lab["t_end"])
    steps = list(range(t2 + 60 * step_h, t_end + 60 * step_h, 60 * step_h))
    res = {"name": name, "step_h": step_h, "steps": len(steps), "L": {}}
    for L in Ls:
        cache, rows = {}, []
        for k, hi in enumerate(steps):
            n = np.searchsorted(t, hi, side="right")
            tg = time.perf_counter()
            A = sp.csr_matrix((np.ones(n), (src[:n], dst[:n])), shape=(N, N)); A.data[:] = 1.0
            r = {"t": hi, "nnz": int(A.nnz), "t_graph": time.perf_counter() - tg}
            # component-wise with reuse
            t0 = time.perf_counter()
            comps = scc_keys(A)
            d_inc = np.zeros((N, L - 1))
            new = {}
            n_re, nodes_re = 0, 0
            for key, nodes in comps.items():
                if key in cache:
                    blk = cache[key]
                else:
                    blk = closed_walk_diagonals(A[nodes][:, nodes].tocsr(), L)
                    n_re += 1; nodes_re += len(nodes)
                new[key] = blk
                d_inc[nodes] = blk
            cache = new
            r["t_inc"] = time.perf_counter() - t0
            r["recomputed_comps"], r["recomputed_nodes"], r["comps"] = n_re, nodes_re, len(comps)
            r["largest_comp"] = int(max((len(v) for v in comps.values()), default=0))
            # component pruning without reuse
            t0 = time.perf_counter()
            d_scc = exact_scc(A, L)
            r["t_scc"] = time.perf_counter() - t0
            assert np.array_equal(d_inc, d_scc), "component-wise result differs from exact_scc"
            if k % full_every == 0 or k == len(steps) - 1:
                t0 = time.perf_counter()
                d_full = exact_full(A, L)
                r["t_full"] = time.perf_counter() - t0
                assert np.allclose(d_full, d_scc), "exact_full differs from exact_scc"
            rows.append(r)
            if k % 24 == 0:
                print(name, L, k, len(steps), {kk: round(v, 3) if isinstance(v, float) else v for kk, v in r.items()},
                      flush=True)
        res["L"][str(L)] = rows
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, f"incremental_{name}.json"), "w") as f:
        json.dump(res, f)


# ------------------------------------------------------------------ driver
def configs(names):
    cfg = []
    for name in names:
        for kind, L in (("bin", 6), ("bin", 12), ("dec", 6)):
            cfg.append((name, kind, L, "exact_scc", "scc", 0, 0))      # reference first
            cfg.append((name, kind, L, "exact_full", "full", 0, 0))
            for method, ss in (("hutch", (16, 64, 256)), ("probe", (64, 256, 1024))):
                for variant in ("full", "scc"):
                    for s in ss:
                        for seed in (0, 1, 2):
                            cfg.append((name, kind, L, method, variant, s, seed))
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare")
    ap.add_argument("--run", nargs=7)
    ap.add_argument("--incremental")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--names", nargs="+", default=["HI-Small", "LI-Small", "HI-Medium", "LI-Medium"])
    ap.add_argument("--timeout", type=int, default=3600)
    a = ap.parse_args()
    if a.prepare:
        prepare(a.prepare)
    elif a.run:
        n, k, L, me, v, s, seed = a.run
        run(n, k, int(L), me, v, int(s), int(seed))
    elif a.incremental:
        incremental(a.incremental)
    elif a.all:
        # one method per process, run one at a time so the timings are not disturbed
        for c in configs(a.names):
            tag = "{}_{}_L{}_{}_{}_s{}_seed{}".format(*c)
            if os.path.exists(os.path.join(OUT, "runs", tag + ".json")):
                continue
            cmd = [sys.executable, "-I", os.path.abspath(__file__), "--run", *map(str, c)]
            try:
                p = subprocess.run(cmd, timeout=a.timeout, capture_output=True, text=True)
                print(p.stdout.strip() or p.stderr.strip()[-400:], flush=True)
                if p.returncode != 0:
                    os.makedirs(os.path.join(OUT, "failed"), exist_ok=True)
                    with open(os.path.join(OUT, "failed", tag + ".txt"), "w") as f:
                        f.write(f"returncode {p.returncode}\n{p.stderr[-4000:]}")
            except subprocess.TimeoutExpired:
                os.makedirs(os.path.join(OUT, "failed"), exist_ok=True)
                with open(os.path.join(OUT, "failed", tag + ".txt"), "w") as f:
                    f.write(f"timeout after {a.timeout} s\n")
                print(tag, "TIMEOUT", flush=True)


if __name__ == "__main__":
    main()
