# Closed-end funds as damped springs: results (2026-12-31)

**Verdict: not adequate.** The strategy looked strong through 2024 and failed the one test on unseen data (2025-2026).
Rules and amendments: `PREREG.md`. Every run: `trials.jsonl`.

## Net results ($1 long, $1 short; half-spread + 5 bps, 3% borrow)
| Strategy | 2002-2012 (design) | 2013-2024 | 2025-2026 (unseen) |
|---|---|---|---|
| FULL_M: springs to NAV, own discount and peers, inertia, dry friction | 1.63 | 1.11, alpha t 4.2 | 0.25 |
| OWN_M: springs to NAV and own discount, dry friction | 1.55 | 1.35, alpha t 5.0 | **0.08 (needed 0.5): FAIL** |
| RAW: textbook discount sort, one spring to NAV | 0.96 | 0.96, alpha t 3.4 | 1.90 |

Numbers are Sharpe ratios. The first version (FULL Q0.5, no friction model) failed 2013-2024 with 0.68.

## What was learned
- Discounts fade, they do not ring: the inertia coefficient is negative in both 1999-2012 (t -5.0) and 2013-2024 (t -4.8).
- The peer network adds nothing beyond the fund's own two springs (alpha t 0.55 on 2013-2024), although real peers beat shuffled ones (p 0.027).
- The spring to NAV holds in every period (one-spring t 7.7, 7.9, 5.6). The spring to the fund's own usual discount, which carried
  2013-2024 (t 8.5), was absent in 2025-2026 (t 0.7). That is why OWN_M failed. This diagnosis was made after the fact.

## Limits
- OWN_M was picked after FULL_M had been seen on 2013-2024, so its 1.35 there is flattered.
- 2025-2026 is 23 months; the standard error of its Sharpe is about 0.7. If the true Sharpe were 1.0, a result this low would occur about 10% of
  the time. The test does not prove the edge is gone; it fails the bar that was set in advance.
- RAW's 1.90 is not a pass: it was a control, it is a known anomaly (Thompson 1978, Pontiff 1995), its 2013-2024 Sharpe is below 1.0, and
  its stressed Sharpe there is 0.31.
- Capacity of OWN_M is about $2M if 90% of traded value stays within 10% of daily volume. It needs shorting: long-only Sharpe is 0.21, alpha t 0.03.
- Borrow cost is an assumption (3%); no lending data was available. 2026 uses closes and 2025 spreads because CRSP ends in 2025.
- The friction step is mathematically the same as portfolio optimization with linear trading costs. No literature search was done for this strategy.
- US 2025-2026 is now used for closed-end funds. The only clean test left there is data that does not exist yet.

## FULL_M re-scored after the user relaxed the physics rule (2026-12-31)
FULL_M (own spring, peer network, dry friction) had failed its 2013-2024 run only on "the physics must add to the simpler version". The user has since allowed that rule to bend, so it was scored again.
No unseen data was used: every year below had already been looked at. Script: `scripts/cef/full_audit.py`.

| | Net Sharpe | Net return a year | Alpha t |
|---|---|---|---|
| 2013-2024 | 1.11 | 3.8% | 4.2 |
| 2025-2026 (23 months) | 0.25 | 0.4% | not computed |
| 2013-2026 pooled | 1.02 | 3.3% | 4.0 |
| Pooled, 1.5x cost and 6% borrow | 0.37 | 0.6% | 1.3 |
| Pooled, 2x cost | 0.53 | 1.4% | 2.0 |
| Pooled, 10% borrow | 0.28 | 0.3% | 0.9 |
| Pooled, trading on day 5 / day 10 | 0.94 / 0.61 | 2.9% / 1.6% | 3.7 / 1.9 |
| Pooled, long only | 0.33 | 0.2% | 0.3 |

Deflated Sharpe 0.956 counting 30 strategies, 0.895 counting 100. Capacity about $1.5M. Negative years: 2015, 2018, 2026.
Reading: it meets the 2013-2024 bar once the physics rule is relaxed, and misses the last check (Sharpe of at least 0.5 on 2025-2026). It is a candidate, not a confirmed strategy. The neighbours do not add
measurably to a fund's own spring (t 0.55), and the re-scoring itself was decided after all results were known.
