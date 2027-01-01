# POD 7: do peer return gaps ring or fade?

Research code for `POD_7_Proposal.pdf`. This repo covers the data layer, the spectral core, the
in-sample estimation, the backtest with costs and all six baselines, the §2.8 evaluator and the
freeze record. The out-of-sample period (2015 onward) is sealed: every analysis function refuses an
end date on or after 2015-01-01. The sealed out-of-sample runner lifts the seal once, only after a verified freeze (D42).

The real-data path is the default. Every command also takes `--synthetic`, which runs the same code on
a seeded synthetic market in `data/synthetic/` (reports in `reports/synthetic/`).
**`scripts/go_live.md` lists the commands in order.**

## Setup (once)

```zsh
uv python install 3.11
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

WRDS login comes only from the environment, never from this repo:

1. Add `export WRDS_USERNAME=<your WRDS username>` to `~/.zshrc`.
2. Run `.venv/bin/python -c "import wrds; wrds.Connection()"` once, approve the Duo push, and answer `y` to create `~/.pgpass`.

## Rebuild from raw: one command per phase

| Phase | Command (add `--synthetic` for the synthetic market) | Output |
|---|---|---|
| 1 data | `PYTHONPATH=src .venv/bin/python -m podseven.data` | `data/raw/*` cached pulls; `data/processed/{daily_total,weekly,universe,edges,universe_diag,factors_daily}.parquet` |
| 2 estimation | `PYTHONPATH=src .venv/bin/python -m podseven.estimate` | `data/processed/{mode_stats,band_estimates,snapshot_log}.parquet`, `data/processed/eig/`, `reports/insample_structure.md`, `reports/insample_beta_vs_lambda.png` |
| 3 backtest | `PYTHONPATH=src .venv/bin/python -m podseven.backtest` | `reports/insample_backtest.md` |
| 4 freeze (team) | `PYTHONPATH=src .venv/bin/python -m podseven.freeze` | `freeze/frozen_config.json` |
| 5 OOS run (team, once) | `PYTHONPATH=src .venv/bin/python -m podseven.sealed_runner` | `freeze/oos_run.lock`, `reports/oos_result.md` |
| tests | `.venv/bin/python -m pytest` | PIT, spectral, residual, synthetic recovery, fit check, backtest gate, freeze |

Phase 1 pulls CRSP daily data for 1997–2014 and the CCM links from WRDS. It also downloads
`tnic3_data.zip` (151 MB) from the Hoberg–Phillips library and three daily factor files from Ken
French's library. Those zips contain years after 2014; the loaders drop them before anything is
cached (DECISIONS.md D23). Delete a cached file in `data/raw/` to force it to be pulled again.

## Reports (in-sample only; a test fails if any carries a date after 2014-12-31)

- `reports/insample_structure.md`, `reports/insample_backtest.md`: real in-sample results (step 2, step 3 commands)
- `reports/synthetic_vs_real.md`: side-by-side preview of the synthetic and real in-sample results
- `reports/freeze_checklist.md`: every parameter with its source, proposals for the authors, freeze and OOS commands
- `reports/synthetic/`: the same reports on the synthetic market
- `paper/draft.md`: write-up of the study and its pre-registered out-of-sample result (outside `reports/`, so it may cite 2015–2024)
- `paper/paper.tex`: the same write-up in LaTeX (standalone; `pdflatex paper.tex` twice)
- `paper2/`: the supplementary peer-momentum analysis in the paper's §supp / draft §5, on 1997–2014 only. It has its own literature notes (`lit_review.md`), registry (`candidates.md`), run log (`attempt_log.md`), results (`dev_results.md`) and runner (`code/devrun.py`). `paper2/work/` holds CRSP-derived data and is git-ignored.

## Layout

- `src/podseven/data.py`: WRDS pulls, delisting returns, CCM links, TNIC, factors, weekly panel, residual u
- `src/podseven/universe.py`: weekly point-in-time universe and TNIC peer edges
- `src/podseven/graph.py`: in-force TNIC year, W_t, L_t
- `src/podseven/spectral.py`: eigendecomposition with cache, λ-bands, same-basis projections
- `src/podseven/estimate.py`: per-band rolling pooled OLS, β-on-λ̄ slope, report
- `src/podseven/signal.py`: forecast of eq. (6), one-pass strategy engine
- `src/podseven/fitcheck.py`: Wasserstein fit check (§2.1)
- `src/podseven/backtest.py`, `costs.py`, `baselines.py`: §2.5–2.7 backtest, costs, the six baselines
- `src/podseven/passfail.py`: the four §2.8 tests
- `src/podseven/freeze.py`: freeze record (§2.4)
- `src/podseven/sealed_runner.py`: the one out-of-sample run (§2.4, §2.8)
- `src/podseven/synthetic.py`: seeded synthetic market in the real on-disk formats
- `config/params.yaml`: every parameter; `DECISIONS.md` explains each open choice

## v2 (branch `v2-networks`): small correlation networks, density matrix, Fourier

v1 is tagged `v1-tnic` and its files are unchanged. v2 lives in `src/netspec/`, with its rules in
`config/params_v2.yaml` and `DECISIONS_V2.md` (locked at Phase 0), tests in `tests/test_v2_*.py`,
reports in `reports_v2/` and data in `data/v2/` (git-ignored). It uses no TNIC, 10-K, Compustat or CCM data.

| Step | Command | Output |
|---|---|---|
| DEV pull (1997-2014) | `PYTHONPATH=src .venv/bin/python -m netspec.data pull` | `data/v2/raw/crsp_{year}.parquet`, `crsp_dsedelist_dev.parquet` |
| DEV caches | `PYTHONPATH=src .venv/bin/python -m netspec.data build` | `data/v2/proc/dev/q_*.npz`, `daily_ret.parquet` |
| one trial | `PYTHONPATH=src .venv/bin/python -m netspec.runner trial --id T01 --reason ... --expected ...` | appends to `reports_v2/trials.jsonl` |
| VAL look (max 3) | `PYTHONPATH=src .venv/bin/python -m netspec.runner val --look 1 --id <trial>` | `reports_v2/val_looks.jsonl`, `reports_v2/val_look_1.md` |
| HOLDOUT (authors, once) | `PYTHONPATH=src .venv/bin/python -m netspec.runner holdout` | `data/v2/holdout.lock`, `reports_v2/holdout_result.md` |
| tests | `.venv/bin/python -m pytest tests/test_v2_*.py` | guard, density matrix, Fourier, recovery, PIT, runners |

Splits: DEV 2000-2014 (all design), VAL 2015-2024 (at most 3 looks; not pristine, since v1 was tested there),
HOLDOUT 1973-1996 (never opened by us). `reports_v2/final.md` holds the verdict.

## Strategy search (branch `heat-and-quakes`)

Later ideas each have a folder `reports_<name>/` with their rules (`PREREG.md`) and outcome (`RESULTS.md`), and code in
`scripts/<name>/` and `src/netspec/edge/`. Recent ones:

| Idea | Outcome | Results | Paper |
|---|---|---|---|
| 30, day-night engine abroad | passes its registered bar, fails on price impact | `reports_engine2/` | `paper3/` |
| 31, closing-auction kicks | passes, edge fading | `reports_kick/` | `paper4/` |
| 32, heat and quakes in stock options | passes after two data repairs, thin options | `reports_quake/` | `paper5/` |
| 33, creep of dividend futures | fails: real effect, smaller than its costs | `reports_creep/` | |

`reports_search/README.md` lists every idea tried after 31 and why it was dropped.
