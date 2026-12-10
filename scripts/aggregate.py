"""Aggregate results/runs/*.json and incremental_*.json into summary.json and tables.md.

    python -I scripts/aggregate.py [results_dir]
"""
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results")
NAMES = ["HI-Small", "LI-Small", "HI-Medium", "LI-Medium"]
SETTINGS = [("bin", 6), ("bin", 12), ("dec", 6)]
METHODS = [("exact_full", "full", 0), ("exact_scc", "scc", 0)] + \
    [("hutch", v, s) for v in ("full", "scc") for s in (16, 64, 256)] + \
    [("probe", v, s) for v in ("full", "scc") for s in (64, 256, 1024)]


def ms(xs):
    xs = np.asarray(xs, float)
    return {"mean": float(xs.mean()), "std": float(xs.std(ddof=1)) if len(xs) > 1 else 0.0, "n": int(len(xs))}


def main():
    runs = defaultdict(list)
    for f in glob.glob(os.path.join(OUT, "runs", "*.json")):
        r = json.load(open(f))
        runs[(r["name"], r["graph"], r["L"], r["method"], r["variant"], r["s"])].append(r)
    summary = {"graphs": {}, "methods": {}, "incremental": {}}
    for name in NAMES:
        for g, L in SETTINGS:
            ref = runs[(name, g, L, "exact_scc", "scc", 0)][0]
            summary["graphs"][f"{name}|{g}|{L}"] = {k: ref[k] for k in ("N", "nnz", "n_scc", "nnz_scc")}
            for me, v, s in METHODS:
                rs = runs[(name, g, L, me, v, s)]
                assert rs, (name, g, L, me, v, s)
                exp_n = 1 if me.startswith("exact") else 3
                assert len(rs) == exp_n, (name, g, L, me, v, s, len(rs))
                acc = [r["accuracy"][f"L{L}"] for r in rs]
                accs = [r["accuracy"] for r in rs]
                summary["methods"][f"{name}|{g}|{L}|{me}|{v}|{s}"] = {
                    "time_s": ms([r["time_test_s"] for r in rs]),
                    "time_train_s": ms([r["time_train_s"] for r in rs]),
                    "rss_peak_gb": ms([r["rss_peak_gb"] for r in rs]),
                    "rss_extra_gb": ms([r["rss_peak_gb"] - r["rss_before_gb"] for r in rs]),
                    "auc_cycle": ms([r["downstream"]["auc_cycle"] for r in rs]),
                    "rec1_cycle": ms([r["downstream"]["rec1_cycle"] for r in rs]),
                    "auc_all": ms([r["downstream"]["auc_all"] for r in rs]),
                    "rec1_all": ms([r["downstream"]["rec1_all"] for r in rs]),
                    "fpr_test": ms([r["downstream"]["fpr_test"] for r in rs]),
                    "spearman": ms([r["spearman_monitor"] for r in rs]),
                    "rel_med_Lmax": ms([a["rel_med"] for a in acc]),
                    "rel_p90_Lmax": ms([a["rel_p90"] for a in acc]),
                    "flag_recall_min": ms([min(a[k]["flag_recall"] for k in a) for a in accs]),
                    "flag_false_Lmax": ms([a["flag_false"] for a in acc]),
                    "neg_Lmax": ms([a["neg"] for a in acc]),
                    "max_abs_diff_vs_scc": rs[0].get("max_abs_diff_vs_scc"),
                }
    for f in glob.glob(os.path.join(OUT, "incremental_*.json")):
        r = json.load(open(f))
        out = {"steps": r["steps"], "step_h": r["step_h"]}
        for L, rows in r["L"].items():
            full = [x["t_full"] for x in rows if "t_full" in x]
            out[L] = {"t_graph": ms([x["t_graph"] for x in rows]),
                      "t_inc": ms([x["t_inc"] for x in rows]),
                      "t_inc_p95": float(np.quantile([x["t_inc"] for x in rows], 0.95)),
                      "t_inc_after_first": ms([x["t_inc"] for x in rows[1:]]),
                      "t_scc": ms([x["t_scc"] for x in rows]),
                      "t_scc_p95": float(np.quantile([x["t_scc"] for x in rows], 0.95)),
                      "t_full": ms(full), "n_full": len(full),
                      "steps_no_recompute": int(sum(x["recomputed_comps"] == 0 for x in rows)),
                      "recomputed_nodes_median": float(np.median([x["recomputed_nodes"] for x in rows])),
                      "comps_last": rows[-1]["comps"], "largest_last": rows[-1]["largest_comp"]}
        summary["incremental"][r["name"]] = out
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)

    # ---- tables.md
    L_ = ["# Closed-walk features at scale: results", "",
          "Test snapshot. Exact methods are deterministic (one run); stochastic methods are mean ± std over seeds 0, 1, 2.",
          "Time is the wall time of the method on the test snapshot; peak is the peak resident memory of the process.", ""]
    for name in NAMES:
        for g, L in SETTINGS:
            gi = summary["graphs"][f"{name}|{g}|{L}"]
            L_ += [f"## {name}, {'binary' if g == 'bin' else 'decayed'} graph, L ≤ {L}", "",
                   f"N = {gi['N']:,}, edges = {gi['nnz']:,}; pruned: {gi['n_scc']:,} accounts, {gi['nnz_scc']:,} edges", "",
                   "| Method | Variant | s | Time (s) | Peak (GB) | Median rel. err. L | Spearman | CYCLE AUC | CYCLE R@1% | Test FPR |",
                   "|---|---|---|---|---|---|---|---|---|---|"]
            for me, v, s in METHODS:
                m = summary["methods"][f"{name}|{g}|{L}|{me}|{v}|{s}"]
                f = lambda k, d=3: (f"{m[k]['mean']:.{d}f}" + (f" ± {m[k]['std']:.{d}f}" if m[k]["n"] > 1 else ""))
                L_.append(f"| {me} | {v} | {s or '–'} | {f('time_s', 2)} | {f('rss_peak_gb', 2)} | {f('rel_med_Lmax')} | "
                          f"{f('spearman')} | {f('auc_cycle')} | {f('rec1_cycle')} | {f('fpr_test')} |")
            L_.append("")
    L_ += ["## Hourly refresh over the test window (binary graph)", "",
           "| Set | L ≤ | Steps | Graph build (s) | Component-wise with reuse (s) | Pruned, no reuse (s) | Whole graph (s) | Steps with nothing recomputed |",
           "|---|---|---|---|---|---|---|---|"]
    for name, o in sorted(summary["incremental"].items()):
        for L in ("6", "12"):
            x = o[L]
            L_.append(f"| {name} | {L} | {o['steps']} | {x['t_graph']['mean']:.3f} | {x['t_inc']['mean']:.3f} (p95 {x['t_inc_p95']:.3f}) | "
                      f"{x['t_scc']['mean']:.3f} (p95 {x['t_scc_p95']:.3f}) | {x['t_full']['mean']:.2f} ({x['n_full']} steps) | {x['steps_no_recompute']} |")
    open(os.path.join(OUT, "tables.md"), "w").write("\n".join(L_) + "\n")
    print("wrote", os.path.join(OUT, "summary.json"), "and tables.md")


if __name__ == "__main__":
    main()
