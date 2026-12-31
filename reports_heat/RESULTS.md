# Physics-based earnings strategies: results (2026-12-31)

## Corrected rerun (split-consistent surprises): FAIL, the edge was the leak

Consensus now from `ibes.statsumu_epsus` (unadjusted); 419 events with a split between consensus and announcement dropped.

| Net of 10 bps + borrow | Period | Sharpe, leaky | Sharpe, fixed | Alpha t, fixed |
|---|---|---|---|---|
| Spring + inertia (weekly, refit on 1998-2012) | 2013-2024 | 0.80 | -0.10 | -0.49 |
| Plain drift, weekly | 2013-2024 | 0.88 | 0.35 | 1.13 |
| Plain drift C1, monthly | 2013-2024 | 1.33 | 0.51 | 1.45 |
| Plain drift C1, monthly | 1998-2024 | 0.97 | 0.07 | -0.49 |

- Leak check: stocks that split in the following 3 years were in the top surprise fifth 43% of the time before the fix, 19.5% after (20% is neutral).
- Gate (net Sharpe >= 0.5 and alpha t >= 2 on 2013-2024): FAIL. By the approved rules there is no international test.
- The C1 confirmation on 1984-1996 in `reports_v2/edge_final.md` used the same mixed inputs. It has not been rerun and should not be relied on.
- Code: `src/netspec/edge/usfix.py`, `scripts/heat/us_fix_run.py`. Log: `trials.jsonl`, mode `us_fix`.

---
# Superseded results

> **INVALID, found 2026-12-31 after these runs.** The surprise is an unadjusted actual (`ibes.actu_epsus`) minus a split-adjusted
> consensus (`ibes.statsum_epsus`). Later splits therefore leak into the signal: AAPL's June 2012 quarter reads 9.32 against a
> consensus of 0.37. Future splitters look like huge positive surprises and future reverse-splitters (GE) like misses.
> Every number below uses that signal, plain earnings drift (C1) included. None is evidence until rerun.

**Verdict: no physics-based version passed.** Two candidates were frozen on 1998-2012 and each run once on 2013-2024.
Both made money after 10 bps costs. Neither reached net Sharpe 1.0, and in neither did the physics beat plain earnings drift.

| 2013-2024, net of 10 bps + borrow | Net Sharpe | Return/yr on $1 per leg | Alpha t | Alpha t over plain drift | Verdict |
|---|---|---|---|---|---|
| Peer-gap filter on the TNIC Laplacian (monthly) | 0.89 | 3.7% | 2.26 | -0.15 | FAIL |
| Restoring force + inertia after earnings (weekly) | 0.80 | 4.9% | 2.99 | 0.57 | FAIL |
| Plain earnings drift, no physics (monthly, C1) | 1.33 | 6.9% | 3.10 | - | benchmark |
| Plain earnings drift, no physics (weekly) | 0.88 | 5.3% | 2.94 | - | benchmark |

- Heat diffusion of news to peers failed in calibration (peer-only alpha t about -0.6) and was not tested on 2013-2024 by itself.
- Peer-gap filter: calibration net Sharpe 1.33 vs 0.86 for plain drift, which vanished out of sample. 200 networks with shuffled
  labels averaged 1.02, above the real network's 0.89.
- Oscillator: announcement inertia added alpha in 1998-2012 (t 2.4) but not in 2013-2024 (t 0.6).
- Costs: at 20 bps one-way the two candidates fall to net Sharpe 0.56 and 0.47; at 30 bps to 0.23 and 0.14.
- Bias: plain drift (C1) was itself selected using 1998-2024, so its 1.33 is not an unseen result.
- 2013-2024 has now been used by two candidates here. Do not tune on it further.

Rules: `PREREG.md`. Every run: `trials.jsonl`. Code: `src/netspec/edge/{heat,osc}.py`, `scripts/heat/`. Tests: `tests/test_{heat,osc}.py`.
