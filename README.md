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

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -e .
# AMLworld files from https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml
# placed in data/ibm_aml/ (<NAME>_Trans.csv, <NAME>_Patterns.txt); data/ is git-ignored
.venv/bin/python -I scripts/prepare.py --name HI-Small          # -> data/ibm_aml_proc/HI-Small.npz
.venv/bin/python -I scripts/walks.py --prepare HI-Small         # labels of the train and test snapshots
.venv/bin/python -I scripts/walks.py --all --names HI-Small     # every method, one process each
.venv/bin/python -I scripts/walks.py --incremental HI-Small     # hourly refresh over the test window
```

Each run writes `results/runs/<NAME>_<graph>_L<Lmax>_<method>_<variant>_s<probes>_seed<seed>.json`.
Methods run one at a time in their own process, so the times and peak memory are not disturbed.

## Layout

```
scripts/prepare.py   parse <NAME>_Trans.csv and <NAME>_Patterns.txt into integer arrays
scripts/walks.py     the four methods, the benchmark driver and the hourly-refresh study
results/             per-run JSON files and the summary tables (added when the runs finish)
```

## Licence

MIT. The AMLworld data are not redistributed here; see the dataset's own licence.
