# Trapped particles: takeover arbitrage found from price fluctuations alone. Rules fixed before any run (2026-12-31)

## Idea
The proposal's oscillator needs a restoring force. A cash takeover bid creates one overnight: the target's price is tied to the offer. Before the bid the price
diffuses in contact with its TNIC neighbours (the heat bath). After it the price sits in a narrow well. By equipartition the variance of a trapped particle is T/k,
so a sudden stiff spring shows up as a collapse of fluctuations: a kick, then a price much colder than its own past and than its neighbours.
No deal database is used. Payoff: the drift to the bottom of the well (the deal closing). Risk: the spring breaks (the deal fails).

## Rules (every number set by argument, none fitted)
- Universe: common stocks (shrcd 10, 11), price >= $5, median daily dollar volume of the last 10 days >= $1M, at most half zero returns in the last 10 days.
- Kick: a one-day return >= +10%, 11 to 60 trading days ago, none since.
- Cold against its past: variance of the last 10 daily returns <= 0.1 x variance over the 120 days ending 11 days before the kick.
- Cold against the bath: same variance <= 0.1 x the median 10-day variance of its TNIC peers on that day (all universe stocks if it has fewer than 3 peers).
- Entry: next day's close. Exit: at the next close once the 10-day variance exceeds 0.4 x the pre-kick variance (the spring broke), after 252 days, or at delisting
  (delisting return included; missing delisting returns: 0 for mergers, -30% otherwise).
- Weights: equal, at most 5% each, long only, no leverage; idle money earns the T-bill rate. Returns are in excess of the T-bill rate.
- Costs per dollar traded: 25 bps before 2001-04-09 (decimalization), 10 bps after. Stress: double.

## Runs on the design years, 1998-07 to 2012 (3)
- JUMP: no physics, every stock with the same kick 11 to 60 days ago, held 60 days. TRAP: cold against its past only. FULL: also cold against the bath.
- Stop bar: drop without a test run unless FULL has net Sharpe >= 1.0, alpha t >= 2, stress net return > 0, and alpha over JUMP + factors t >= 2.

## One run on 2013-2024, pass bar, all required
1. Net Sharpe >= 1.0. 2. Net alpha t >= 2 on FF5 + Mom + ST_Rev + equal-weight universe (monthly, Newey-West 6).
3. Net return > 0 in 2013-2018, in 2019-2024 and in the stress case. 4. Physics: alpha over JUMP + factors t >= 2.
CRSP 2025 stays unpulled for stocks as a last check.

## Honesty
Eighth candidate of this session. Merger arbitrage is a known premium (Mitchell and Pulvino 2001). New, as far as I know: finding the deals from a fluctuation
collapse relative to the product-network bath, with no deal data. US stock returns 2013-2024 were used by other candidates in this project, but not by this rule.

## Design round 1 (1998-2012): FAIL. FULL net Sharpe 0.34, alpha t 0.30
The bath test raises the share of entries that are delisted within a year from 21% (TRAP) to 54% (FULL). The rest are ordinary stocks cooling down.

## Amendment 1 (design round 2, the last one)
The two temperature thresholds are set by purity, without looking at returns: over own in {0.1, 0.05, 0.03} and bath in {0.1, 0.05, 0.03, 0.02}, take the loosest
pair (most entries) whose share of entries delisted by merger (codes 200-399) within 252 days on 1998-2012 is at least 85% with at least 40 entries a year;
if none reaches 85%, the purest pair with at least 40 entries a year. Then one return run with that pair. Same stop bar. If it fails, the idea is dropped.

## Outcome: DROPPED after design round 2, no 2013-2024 run
Purity rule picked own 0.03, bath 0.05 (86% real mergers, 99 entries a year). Net Sharpe 0.39, alpha t 0.61. The detector works; the premium is too small.
