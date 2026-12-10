"""Every number, table and figure of the paper, from the files in results/.

Each value the text quotes is computed here and every comparison the text makes is asserted, so the
script fails if the results stop supporting a sentence. It writes

  results/paper_values.json   the quoted values
  results/paper_tables.tex    the five tables (LaTeX)
  figures/tradeoff.png        time against cycle-account AUC, HI-Medium, binary graph, L_max = 12
  figures/refresh.png         hourly refresh times, HI-Small, L_max = 12

    .venv/bin/python -I scripts/figures.py       # after aggregate.py and extras.py
"""
import json
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RES = os.path.join(ROOT, "results")
FIGS = os.path.join(ROOT, "figures")
NAMES = ["HI-Small", "LI-Small", "HI-Medium", "LI-Medium"]
SETTINGS = [("bin", 6), ("bin", 12), ("dec", 6)]

S = json.load(open(os.path.join(RES, "summary.json")))
H = json.load(open(os.path.join(RES, "hubs.json")))
INC = {n: json.load(open(os.path.join(RES, f"incremental_{n}.json"))) for n in ("HI-Small", "LI-Small")}
M, G, I = S["methods"], S["graphs"], S["incremental"]


def m(n, g, L, me, v, s, k):
    return M[f"{n}|{g}|{L}|{me}|{v}|{s}"][k]["mean"]


def ex(n, g, L, k, v="scc"):
    return m(n, g, L, "exact_" + v, v, 0, k)


def f2(x):
    return f"{x:.2f}"


def f3(x):
    return f"{x:.3f}"


def comma(x):
    return f"{int(x):,}"


APPROX = [("hutch", v, s) for v in ("full", "scc") for s in (16, 64, 256)] + \
    [("probe", v, s) for v in ("full", "scc") for s in (64, 256, 1024)]
V = {}

# ---------------------------------------------------------------- exact computation
speed = {}
memr = {}
for n in NAMES:
    for g, L in SETTINGS:
        # Proposition 1: identical features, hence identical detection
        assert M[f"{n}|{g}|{L}|exact_full|full|0"]["max_abs_diff_vs_scc"] < 1e-6 * max(1.0, 1.0)
        for k in ("auc_cycle", "rec1_cycle", "spearman"):
            assert ex(n, g, L, k, "full") == ex(n, g, L, k), (n, g, L, k)
        speed[(n, g, L)] = ex(n, g, L, "time_s", "full") / ex(n, g, L, "time_s")
        memr[(n, g, L)] = ex(n, g, L, "rss_peak_gb", "full") / ex(n, g, L, "rss_peak_gb")
V["SPEED_MIN"], V["SPEED_MAX"] = comma(round(min(speed.values()))), comma(round(max(speed.values())))
V["MEMR_MIN"] = f"{min(memr.values()):.1f}"
V["MEMR_MAX"] = f"{max(memr.values()):.1f}"
# "the gain grows with the walk length and the graph size" (binary graph)
for n in NAMES:
    assert speed[(n, "bin", 12)] > speed[(n, "bin", 6)], n
for L in (6, 12):
    for a, b in (("HI-Small", "HI-Medium"), ("LI-Small", "LI-Medium")):
        assert speed[(b, "bin", L)] > speed[(a, "bin", L)], (a, b, L)
assert max(speed, key=speed.get) == ("HI-Medium", "bin", 12)

V["HM12_FULL_T"] = f"{ex('HI-Medium', 'bin', 12, 'time_s', 'full'):.0f}"
V["HM12_SCC_T"] = f2(ex("HI-Medium", "bin", 12, "time_s"))
V["HM12_FULL_M"] = f"{ex('HI-Medium', 'bin', 12, 'rss_peak_gb', 'full'):.1f}"
V["HM12_SCC_M"] = f"{ex('HI-Medium', 'bin', 12, 'rss_peak_gb'):.1f}"
peaks = [M[k]["rss_peak_gb"]["mean"] for k in M if k.startswith("HI-Medium|bin|12|")]
V["HM12_MIN_PEAK"] = f"{min(peaks):.1f}"
assert ex("HI-Medium", "bin", 12, "rss_peak_gb") - min(peaks) < 0.1
V["N_MAX_M"] = f"{max(G[f'{n}|bin|6']['N'] for n in NAMES) / 1e6:.1f}"
share = {n: 100 * G[f"{n}|bin|6"]["n_scc"] / G[f"{n}|bin|6"]["N"] for n in NAMES}
V["SCC_SHARE_MIN"], V["SCC_SHARE_MAX"] = f"{min(share.values()):.1f}", f"{max(share.values()):.1f}"
V["PRUNE_MIN"], V["PRUNE_MAX"] = f"{100 - max(share.values()):.0f}", f"{100 - min(share.values()):.0f}"
dec_max = max(G[f"{n}|dec|6"]["n_scc"] for n in NAMES)
V["DEC_SCC_MAX"] = comma(math.ceil(dec_max / 1000) * 1000)
assert dec_max < math.ceil(dec_max / 1000) * 1000
V["HM_TOP1_DEG"], V["HM_TOP1_KEPT"] = comma(H["HI-Medium"]["top1_deg"]), comma(H["HI-Medium"]["top1_kept"])
V["HM_MAX_KEPT"] = comma(H["HI-Medium"]["max_deg_pruned"])
assert H["HI-Medium"]["top1_kept"] < 0.001 * H["HI-Medium"]["top1_deg"]
V["SUMSQ_MIN"] = comma(round(min(h["sumsq_ratio"] for h in H.values())))
V["SUMSQ_MAX"] = comma(round(max(h["sumsq_ratio"] for h in H.values())))

for tag, n in (("HM", "HI-Medium"), ("LM", "LI-Medium")):
    for L in (6, 12):
        V[f"{tag}{L}_EXACT_AUC"] = f3(ex(n, "bin", L, "auc_cycle"))
        V[f"{tag}{L}_EXACT_REC"] = f3(ex(n, "bin", L, "rec1_cycle"))
    assert ex(n, "bin", 12, "auc_cycle") > ex(n, "bin", 6, "auc_cycle")
    assert ex(n, "bin", 12, "rec1_cycle") > ex(n, "bin", 6, "rec1_cycle")

# ---------------------------------------------------------------- estimators
MED = ("HI-Medium", "LI-Medium")
hutch_full_auc = [m(n, "bin", 12, "hutch", "full", s, "auc_cycle") for n in MED for s in (16, 64, 256)]
V["HUTCH_FULL_BEST"] = f3(max(hutch_full_auc))
rho_full = [m(n, "bin", 12, me, "full", s, "spearman") for n in MED for me, v, s in APPROX if v == "full"]
V["RHO_FULL_MAX"] = f3(max(rho_full))
assert max(rho_full) < 0.6
pf_auc = [m(n, "bin", 12, "probe", "full", s, "auc_cycle") for n in MED for s in (64, 256, 1024)]
pf_rec = [m(n, "bin", 12, "probe", "full", s, "rec1_cycle") for n in MED for s in (64, 256, 1024)]
V["PROBE_FULL_AUC_BEST"], V["PROBE_FULL_REC_BEST"] = f3(max(pf_auc)), f3(max(pf_rec))
assert max(pf_auc) > max(hutch_full_auc)
for n in MED:
    assert max(hutch_full_auc) < ex(n, "bin", 12, "auc_cycle") - 0.2
    assert max(pf_rec) < 0.5 * ex(n, "bin", 12, "rec1_cycle")
    # colour probing inflates licit training scores: a higher threshold than exact
    for s in (64, 256, 1024):
        assert M[f"{n}|bin|12|probe|full|{s}"]["fpr_test"]["mean"] < 1.0
t_p1024 = m("HI-Medium", "bin", 12, "probe", "full", 1024, "time_s")
V["HM12_PROBE1024_T"] = f"{t_p1024:.1f}"
ratio = t_p1024 / ex("HI-Medium", "bin", 12, "time_s")
V["HM12_PROBE1024_RATIO"] = str(int(ratio // 10 * 10))
assert ratio > int(ratio // 10 * 10)
# estimators on the whole graph are slower than exact pruning (every set and setting)
for n in NAMES:
    for g, L in SETTINGS:
        for me, v, s in APPROX:
            if v == "full":
                assert m(n, g, L, me, v, s, "time_s") > ex(n, g, L, "time_s"), (n, g, L, me, s)
# on the pruned graph: still short of exact recall on both Medium sets
for n in MED:
    for me, v, s in APPROX:
        if v == "scc":
            assert m(n, "bin", 12, me, v, s, "rec1_cycle") < ex(n, "bin", 12, "rec1_cycle") - 0.3
# decayed graphs: probing with 1024 colours on the pruned graph matches the exact ranking
dec_rho = [m(n, "dec", 6, "probe", "scc", 1024, "spearman") for n in NAMES]
assert min(dec_rho) >= 0.999
# on the pruned graph the estimators take about as long as exact pruning
rat = [m(n, g, L, me, v, s, "time_s") / ex(n, g, L, "time_s") for n in NAMES for g, L in SETTINGS
       for me, v, s in APPROX if v == "scc"]
V["SCC_EST_RATIO_MIN"], V["SCC_EST_RATIO_MAX"] = f"{min(rat):.1f}", f"{max(rat):.0f}"
# gains of probing come from its error: they shrink as colours are added
up = [(n, g, L) for n in NAMES for g, L in SETTINGS
      if m(n, g, L, "probe", "scc", 64, "auc_cycle") > ex(n, g, L, "auc_cycle") + 0.005]
V["PROBE64_UP"] = str(len(up))
for key in up:
    assert m(*key, "probe", "scc", 64, "auc_cycle") > m(*key, "probe", "scc", 1024, "auc_cycle"), key
ls = [m("LI-Small", "bin", 12, "probe", "scc", s, "auc_cycle") for s in (64, 256, 1024)]
assert ls[0] > ls[1] > ls[2] > ex("LI-Small", "bin", 12, "auc_cycle")
V["LS12_P64"], V["LS12_P256"], V["LS12_P1024"] = map(f3, ls)
V["LS12_EXACT"] = f3(ex("LI-Small", "bin", 12, "auc_cycle"))

# component membership
MB = json.load(open(os.path.join(RES, "membership.json")))
bauc = [MB[f"{n}|bin"]["auc_cycle"] for n in NAMES]
V["MEMB_BIN_AUC_MIN"], V["MEMB_BIN_AUC_MAX"] = f3(min(bauc)), f3(max(bauc))
assert all(MB[f"{n}|bin"]["cyc_in"] == 1.0 for n in NAMES)
blic = [100 * MB[f"{n}|bin"]["lic_in"] for n in NAMES]
V["MEMB_BIN_LIC_MIN"], V["MEMB_BIN_LIC_MAX"] = f"{min(blic):.1f}", f"{max(blic):.1f}"
beats = sum(MB[f"{n}|bin"]["auc_cycle"] > ex(n, "bin", 12, "auc_cycle") for n in NAMES)
V["MEMB_BEATS_L12"] = {3: "three", 4: "all", 2: "two", 1: "one"}[beats]
assert beats == 3
dcyc = [100 * MB[f"{n}|dec"]["cyc_in"] for n in NAMES]
dlic = [100 * MB[f"{n}|dec"]["lic_in"] for n in NAMES]
assert max(dcyc) == 100.0
V["MEMB_DEC_CYC_MIN"] = f"{min(dcyc):.0f}"
V["MEMB_DEC_LIC_MIN"], V["MEMB_DEC_LIC_MAX"] = f"{min(dlic):.1f}", f"{max(dlic):.1f}"
assert all(MB[f"{n}|dec"]["auc_cycle"] > ex(n, "dec", 6, "auc_cycle") for n in NAMES)

# ---------------------------------------------------------------- hourly refresh
inc_scc = [I[n][L]["t_scc"]["mean"] for n in I for L in ("6", "12")]
inc_full = [I[n][L]["t_full"]["mean"] for n in I for L in ("6", "12")]
inc_re = [I[n][L]["t_inc"]["mean"] for n in I for L in ("6", "12")]
V["INC_SCC_MS_MIN"], V["INC_SCC_MS_MAX"] = f"{1000 * min(inc_scc):.0f}", f"{1000 * max(inc_scc):.0f}"
V["INC_FULL_S_MIN"], V["INC_FULL_S_MAX"] = f"{min(inc_full):.1f}", f"{max(inc_full):.1f}"
V["INC_REUSE_MS_MIN"], V["INC_REUSE_MS_MAX"] = f"{1000 * min(inc_re):.0f}", f"{1000 * max(inc_re):.0f}"
V["INC_GRAPH_MS"] = f"{1000 * np.mean([I[n][L]['t_graph']['mean'] for n in I for L in ('6', '12')]):.0f}"
for n in I:
    for L in ("6", "12"):
        assert I[n][L]["t_inc"]["mean"] > I[n][L]["t_scc"]["mean"]
V["INC_STEPS_HI"], V["INC_STEPS_LI"] = str(I["HI-Small"]["steps"]), str(I["LI-Small"]["steps"])
nochange = [I[n][L]["steps_no_recompute"] / I[n]["steps"] for n in I for L in ("6", "12")]
V["INC_NOCHANGE_MIN"] = f"{math.floor(100 * min(nochange))} per cent"
largest = []
for n, r in INC.items():
    for L, rows in r["L"].items():
        ch = [x for x in rows[1:] if x["recomputed_comps"] > 0]
        largest.append(sum(x["recomputed_nodes"] >= x["largest_comp"] for x in ch) / len(ch))
V["INC_LARGEST_PCT"] = f"{math.floor(100 * min(largest))}"
assert min(largest) > 0.9

# ---------------------------------------------------------------- tables
def table(label, caption, spec, head, rows, star=False):
    env = "table*" if star else "table"
    return "\n".join([f"\\begin{{{env}}}[t]", f"\\caption{{{caption}}}", f"\\label{{tab:{label}}}", "\\centering",
                      "\\footnotesize", "\\renewcommand{\\arraystretch}{1.12}", f"\\begin{{tabular}}{{{spec}}}",
                      "\\toprule", *head, "\\midrule", *[" & ".join(r) + "\\\\" for r in rows], "\\bottomrule",
                      "\\end{tabular}", f"\\end{{{env}}}"])


rows = []
for n in NAMES:
    gb, gd = G[f"{n}|bin|6"], G[f"{n}|dec|6"]
    rows.append([n, comma(gb["N"]), comma(gb["nnz"]), comma(gb["n_scc"]), f"{share[n]:.1f}", comma(gb["nnz_scc"]),
                 comma(gd["nnz"]), comma(gd["n_scc"])])
TAB_DATA = table("data", "Test graphs and their pruned versions (accounts in components of more than one node, and the edges inside those components).",
                 "p{1.5cm}p{1.6cm}p{1.6cm}p{1.6cm}p{1.2cm}p{1.6cm}p{1.6cm}p{1.6cm}",
                 ["Set & Accounts & Edges & Pruned accounts & Pruned (\\%) & Pruned edges & Decayed edges & Decayed pruned accounts\\\\"],
                 rows, star=True)

rows = []
for n in NAMES:
    for g, L in SETTINGS:
        rows.append([n, "binary" if g == "bin" else "decayed", str(L),
                     f2(ex(n, g, L, "time_s", "full")), f"{ex(n, g, L, 'rss_peak_gb', 'full'):.1f}",
                     f2(ex(n, g, L, "time_s")), f"{ex(n, g, L, 'rss_peak_gb'):.1f}", comma(round(speed[(n, g, L)])),
                     f3(ex(n, g, L, "auc_cycle")), f3(ex(n, g, L, "rec1_cycle"))])
TAB_EXACT = table("exact", "Exact computation on the whole graph and on the pruned graph (time in seconds, peak memory in GB). Both give the same features, hence the same cycle-account AUC and recall at 1\\% false positives.",
                  "p{1.5cm}p{1.2cm}p{0.7cm}p{1.4cm}p{1.2cm}p{1.4cm}p{1.2cm}p{1.2cm}p{1.2cm}p{1.2cm}",
                  ["Set & Graph & $L_{\\max}$ & Whole: time & Whole: peak & Pruned: time & Pruned: peak & Speed-up & AUC & Recall\\\\"],
                  rows, star=True)

NAME = {"hutch": "Stochastic", "probe": "Probing"}
rows = []
for me, v, s in [("exact_full", "full", 0), ("exact_scc", "scc", 0)] + APPROX:
    lab = "Exact" if me.startswith("exact") else NAME[me]
    r = [lab, "whole" if v == "full" else "pruned", str(s) if s else "--"]
    for n in MED:
        k = M[f"{n}|bin|12|{me}|{v}|{s}"]
        sd = (lambda key: f" $\\pm$ {k[key]['std']:.3f}" if k[key]["n"] > 1 else "")
        r += [f2(k["time_s"]["mean"]), f"{k['spearman']['mean']:.2f}", f3(k["auc_cycle"]["mean"]) + sd("auc_cycle"),
              f3(k["rec1_cycle"]["mean"]) + sd("rec1_cycle")]
    rows.append(r)
TAB_APPROX = table("approx", "Exact computation and the estimators on the Medium sets, binary graph, $L_{\\max}=12$: time (s), Spearman correlation with the exact score, cycle-account AUC and recall at 1\\% false positives (mean $\\pm$ standard deviation over three seeds for the estimators). $s$ is the number of probes or colours.",
                   "p{1.3cm}p{0.9cm}p{0.6cm}p{0.9cm}p{0.6cm}p{1.6cm}p{1.6cm}p{0.9cm}p{0.6cm}p{1.6cm}p{1.6cm}",
                   ["Method & Graph & $s$ & \\multicolumn{4}{c}{HI-Medium} & \\multicolumn{4}{c}{LI-Medium}\\\\",
                    " & & & Time & $\\rho$ & AUC & Recall & Time & $\\rho$ & AUC & Recall\\\\"],
                   rows, star=True)

rows = []
for n in NAMES:
    r = [n]
    for g, L in (("bin", 12), ("dec", 6)):
        b = MB[f"{n}|{g}"]
        r += [f"{100 * b['cyc_in']:.1f}", f"{100 * b['lic_in']:.1f}", f3(b["auc_cycle"]), f3(ex(n, g, L, "auc_cycle"))]
    rows.append(r)
TAB_MEMB = table("memb", "Membership of a component of more than one node as a score: share of cycle and licit accounts that are members (\\%), its cycle-account AUC, and the AUC of the exact walk score ($L_{\\max}=12$ on the binary graph, $L_{\\max}=6$ on the decayed graph) for comparison.",
                 "p{1.4cm}p{0.8cm}p{0.8cm}p{0.9cm}p{0.9cm}p{0.8cm}p{0.8cm}p{0.9cm}p{0.9cm}",
                 ["Set & \\multicolumn{4}{c}{Binary graph} & \\multicolumn{4}{c}{Decayed graph}\\\\",
                  " & Cycle & Licit & AUC & Walks & Cycle & Licit & AUC & Walks\\\\"], rows, star=True)

rows = []
for n in ("HI-Small", "LI-Small"):
    for L in ("6", "12"):
        x = I[n][L]
        rows.append([n, L, f"{1000 * x['t_scc']['mean']:.0f}", f"{1000 * x['t_scc_p95']:.0f}",
                     f"{1000 * x['t_inc']['mean']:.0f}", f"{x['t_full']['mean']:.2f}"])
TAB_INC = table("inc", "Hourly refresh of the exact features over the test period: mean and 95th-percentile time per hour on the pruned graph, mean time with reuse of unchanged components (ms), and mean time on the whole graph (s, every 24th hour).",
                "p{1.3cm}p{0.7cm}p{1.1cm}p{1.1cm}p{1.1cm}p{1.1cm}",
                ["Set & $L_{\\max}$ & Pruned & Pruned p95 & Reuse & Whole (s)\\\\"], rows)

# ---------------------------------------------------------------- figures
os.makedirs(FIGS, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
COL = {("exact", "full"): "#6b6b6b", ("exact", "scc"): "#1f1f1f", ("hutch", "full"): "#c9733a",
       ("hutch", "scc"): "#e8b48c", ("probe", "full"): "#2f6fa8", ("probe", "scc"): "#8fbbe0"}
MK = {"exact": "s", "hutch": "o", "probe": "^"}
LAB = {("exact", "full"): "Exact, whole graph", ("exact", "scc"): "Exact, pruned",
       ("hutch", "full"): "Stochastic, whole", ("hutch", "scc"): "Stochastic, pruned",
       ("probe", "full"): "Probing, whole", ("probe", "scc"): "Probing, pruned"}
fig, ax = plt.subplots(figsize=(3.4, 2.5), dpi=300)
for fam, v in COL:
    pts = [("exact_" + v, v, 0)] if fam == "exact" else [(fam, v, s) for f_, v_, s in APPROX if f_ == fam and v_ == v]
    xs = [m("HI-Medium", "bin", 12, a, b, c, "time_s") for a, b, c in pts]
    ys = [m("HI-Medium", "bin", 12, a, b, c, "auc_cycle") for a, b, c in pts]
    ax.plot(xs, ys, marker=MK[fam], color=COL[(fam, v)], lw=0.8 if len(xs) > 1 else 0, ms=5, label=LAB[(fam, v)])
    for (a, b, c), x, y in zip(pts, xs, ys):
        if c:
            ax.annotate(str(c), (x, y), textcoords="offset points", xytext=(2, 4), fontsize=6, color="#444444")
ax.set_xscale("log")
ax.set_ylim(0.55, 0.99)
ax.set_xlabel("Time on the test snapshot (s)")
ax.set_ylabel("Cycle-account AUC")
ax.legend(fontsize=6, frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.55))
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "tradeoff.png"))
plt.close(fig)

rows = INC["HI-Small"]["L"]["12"]
t0 = rows[0]["t"] - 60
h = [(x["t"] - t0) / 60 for x in rows]
fig, ax = plt.subplots(figsize=(3.4, 2.3), dpi=300)
ax.plot(h, [1000 * x["t_scc"] for x in rows], color=COL[("exact", "scc")], lw=0.8, label="Pruned, recomputed")
ax.plot(h, [1000 * x["t_inc"] for x in rows], color=COL[("probe", "scc")], lw=0.8, label="Pruned, reuse of components")
hf = [(x["t"] - t0) / 60 for x in rows if "t_full" in x]
ax.plot(hf, [1000 * x["t_full"] for x in rows if "t_full" in x], "s", color=COL[("exact", "full")], ms=3.5,
        label="Whole graph")
ax.set_yscale("log")
ax.set_xlabel("Hours into the test period")
ax.set_ylabel("Refresh time (ms)")
ax.legend(fontsize=6, frameon=False, loc="center right")
fig.tight_layout()
fig.savefig(os.path.join(FIGS, "refresh.png"))
plt.close(fig)

# ---------------------------------------------------------------- output
open(os.path.join(RES, "paper_tables.tex"), "w", encoding="utf-8").write(
    "\n\n".join([TAB_DATA, TAB_EXACT, TAB_APPROX, TAB_MEMB, TAB_INC]) + "\n")
json.dump(V, open(os.path.join(RES, "paper_values.json"), "w"), indent=1)
print(len(V), "values, 5 tables, 2 figures")
