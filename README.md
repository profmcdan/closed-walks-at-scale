# Closed-walk features at scale: exact versus approximate

Code and results for the paper

> D. T. Ale, E. O. Ogunti, S. A. Oyetunji, A. A. Ponnle and K. B. Adedeji,
> *Exact closed-walk features for large transaction graphs: strongly connected component pruning
> versus randomised diagonal estimation*, manuscript, 2026.

Per-account closed-walk counts $(A^L)_{ii}$, $L = 2,\dots,L_{\max}$, are cycle features for
money-laundering detection. On transaction graphs with very busy accounts, the powers $A^L$ fill in
quickly, so computing these diagonals is the expensive step. This repository measures, on the four
AMLworld sets HI-Small, LI-Small, HI-Medium and LI-Medium (Altman et al., NeurIPS 2023):

- **exact, whole graph**: $\mathrm{diag}(A^L)=\mathrm{rowsum}(A^a\circ(A^{L-a})^\top)$, $a=\lceil L/2\rceil$;
- **exact, component-pruned**: the same on the graph that keeps only the edges inside strongly
  connected components (a closed walk never leaves the component of its start), so the result is
  identical, checked on every run;
- **stochastic diagonal estimation** (Bekas et al., 2007) with 16, 64 and 256 Rademacher probes;
- **random colour probing** with 64, 256 and 1024 colours, an upper bound on every diagonal entry;

each on the binary graph of all transfers ($L_{\max}$ = 6 and 12) and on an exponentially decayed
graph ($\tau$ = 72 h, $L_{\max}$ = 6). Every run records wall time, peak memory, agreement with the
exact diagonals, and detection of the generator's CYCLE accounts by the training-free score
$M_i=\sum_L 2^{-L}(A^L)_{ii}$ at a 1% false-positive threshold fixed on the training window.
A second experiment refreshes the exact features every hour over the test window, recomputing only
the components that changed, and checks the result against a full recomputation at every step.

## Main results

Binary graph of all transfers, test snapshot (`results/tables.md` has every method and setting).
Pruning to strongly connected components gives exactly the same diagonals as the whole graph
(checked on every run) at a small fraction of the time and memory:

| Set | L ≤ | Whole graph: time, peak | Pruned: time, peak | Speed-up | CYCLE AUC (both) | CYCLE recall @1% FPR (both) |
|---|---|---|---|---|---|---|
| HI-Small | 6 | 0.83 s, 1.6 GB | 0.02 s, 0.5 GB | 36× | 0.701 | 0.419 |
| HI-Small | 12 | 4.74 s, 4.4 GB | 0.03 s, 0.6 GB | 165× | 0.987 | 1.000 |
| LI-Small | 6 | 1.71 s, 2.7 GB | 0.03 s, 0.7 GB | 66× | 0.634 | 0.286 |
| LI-Small | 12 | 9.32 s, 8.0 GB | 0.03 s, 0.7 GB | 285× | 0.724 | 0.469 |
| HI-Medium | 6 | 22.89 s, 15.7 GB | 0.13 s, 2.5 GB | 172× | 0.678 | 0.388 |
| HI-Medium | 12 | 572.18 s, 16.4 GB | 0.28 s, 2.6 GB | 2,048× | 0.934 | 0.916 |
| LI-Medium | 6 | 24.54 s, 15.3 GB | 0.12 s, 2.5 GB | 209× | 0.602 | 0.239 |
| LI-Medium | 12 | 285.18 s, 15.8 GB | 0.21 s, 2.5 GB | 1,389× | 0.918 | 0.889 |

The approximations are not worth it. On HI-Medium with L ≤ 12, stochastic estimation on the whole
graph with 256 probes takes 12.1 s and reaches a CYCLE AUC of
0.616 (exact 0.934); colour probing with 1024 colours takes
40.8 s and its CYCLE recall at 1% FPR is 0.202 (exact 0.916).
On the pruned graph both are about as fast as the exact computation, and still less accurate.

Hourly refresh over the test window (`results/incremental_*.json`): recomputing the exact features on
the pruned graph takes 26 ms per hour on HI-Small and 32 ms on LI-Small (L ≤ 12),
against 4.5 s and 9.2 s on the whole graph. Reusing unchanged components is slower
(45 and 63 ms), because the bookkeeping costs more than recomputing the pruned graph.

Times are single-process wall times on an Apple M5 Max with 36 GB of memory; peak is the
peak resident memory of the process, including the loaded transactions.

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -e .
# AMLworld files from https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml
# placed in data/ibm_aml/ (<NAME>_Trans.csv, <NAME>_Patterns.txt); data/ is git-ignored
.venv/bin/python -I scripts/prepare.py --name HI-Small          # -> data/ibm_aml_proc/HI-Small.npz
.venv/bin/python -I scripts/walks.py --prepare HI-Small         # labels of the train and test snapshots
.venv/bin/python -I scripts/walks.py --all --names HI-Small     # every method, one process each
.venv/bin/python -I scripts/walks.py --incremental HI-Small     # hourly refresh over the test window
.venv/bin/python -I scripts/aggregate.py                        # results/summary.json, results/tables.md
.venv/bin/python -I scripts/extras.py                           # results/hubs.json, results/membership.json (all four sets)
.venv/bin/python -I scripts/figures.py                          # the paper's values, tables and figures
```

Each run writes `results/runs/<NAME>_<graph>_L<Lmax>_<method>_<variant>_s<probes>_seed<seed>.json`.
Methods run one at a time in their own process, so the times and peak memory are not disturbed.

## Layout

```
scripts/prepare.py   parse <NAME>_Trans.csv and <NAME>_Patterns.txt into integer arrays
scripts/walks.py     the four methods, the benchmark driver and the hourly-refresh study
scripts/aggregate.py summary.json and tables.md from the per-run files
scripts/extras.py    hub degrees before and after pruning, and component membership as a score
scripts/figures.py   every value, table and figure of the paper, with the paper's claims asserted
results/             per-run JSON files, the hourly-refresh runs, summary.json, tables.md,
                     hubs.json, membership.json, paper_values.json and paper_tables.tex
figures/             tradeoff.png (time against cycle-account AUC) and refresh.png (hourly refresh)
```

## Licence

MIT. The AMLworld data are not redistributed here; see the dataset's own licence.
