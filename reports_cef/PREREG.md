# Ring or fade where a spring exists: closed-end funds. Rules fixed before any return was pulled (2026-12-31)

## Idea
The proposal asked whether peer return gaps behave like damped oscillators. For operating companies they do not: nothing ties a
price to its peers. A closed-end fund's price is tied to something, its net asset value (NAV). So the same equation is tested where a restoring force exists.

State: x = log(price / NAV), the displacement from the anchor. Per fund i and month t:

    velocity(t+1) = a dx(t) - k0 x(t) - k [x(t) - rest(t)] - kappa [L x(t)]

- a: inertia (a > 0 rings or overshoots, a < 0 snaps back); k0: spring to NAV; k: spring to the fund's own usual discount
  (rest = trailing mean, up to 36 months, at least 12); kappa: springs between peer funds, L = I - row-normalized W.
- W: each fund's 10 most correlated peers by monthly NAV changes over the past 36 months (at least 24), weights = correlation.
- Physics prediction, as in the proposal: reversion grows with the network eigenvalue, b(lambda) = k_total + kappa lambda.

## Data
- NAV: Compustat `secm.navm`, month-end. Prices, quotes, returns: CRSP daily, share codes 14, 15, 44, 45. Data from 1997 on (1973-1996 stays sealed).
- Link: CCM, kept only where the Compustat and CRSP month-end prices agree within 2%.
- Prices are bid/ask midpoints everywhere, so bid-ask bounce cannot create fake reversion.
- Universe at month-end: price >= $3, 60-day median dollar volume >= $250k, 12+ months of discounts, |x| < 0.7.

## Trading
- Signal at month-end; trade at the close of the 3rd trading day after, so the NAV is public. Hold to the next trade date.
- Costs per trade: the fund's own quoted half-spread that day + 5 bps. Borrow 3%/yr on shorts. Stress: 1.5x trading cost, 6% borrow.
- $1 long, $1 short. Delisting returns included.

## Design stage: 1999-2012 only
- Coefficients: pooled OLS of the next holding-period midpoint return minus the peers' average return on the four forces, 1999-2012, then frozen.
- Books: Q = equal-weight top minus bottom fifth of the forecast. N = weights proportional to (forecast - peers' forecast) / variance, capped at 5%.
- Models: RAW (discount only, the known anomaly), OWN (k0, k; no network, no inertia), FULL (all four). 2 books x 3 models = 6 runs.
- Pick: the FULL book with the higher net Sharpe over 2002-2012 (after US decimalization, when spreads became comparable to today's).

## One run on 2013-2024. Pass bar, all required
1. Net Sharpe >= 1.0.
2. Net alpha t >= 2 on FF5 + Mom + ST_Rev + the equal-weight closed-end fund return (Newey-West, 6 lags).
3. Net return > 0 in 2013-2018 and 2019-2024, and under stress costs.
4. Physics matters: FULL has alpha over OWN (same book) + factors with t >= 2.
Reported anyway: long leg alone vs the fund universe, later execution, shuffled networks, reversion by eigenvalue band.

## Honesty
Discount reversion itself is known (Thompson 1978; Pontiff 1995). What is new here, as far as I know, is the network-coupled
damped-oscillator form and its eigenvalue prediction. This is the fourth candidate family tried this session
(earnings heat/gap, earnings oscillator, thermal portfolio), the first on this data.

## Design round 1 (1999-2012; 2013-2024 not run)
Peer springs dominate (kappa t = 7.0), inertia is negative (t = -5.0). Net Sharpe 2002-2012: RAW_Q 0.96, OWN_Q 0.93, FULL_Q 0.99, N books 0.49-0.71.
FULL has the best gross Sharpe (2.07 / 2.47) but trades twice as much as RAW, and costs remove the gain.

## Amendment 1: friction (design round 2, 1999-2012 only)
Static friction: a position is kept until the force on it has clearly changed.
- Q book: enter in the top/bottom fifth, leave only when the forecast rank falls past `exit` (0.35 or 0.50 from the end; 0.20 = round 1).
- N book: overdamped position, w = w_prev + eta (target - w_prev), eta in {0.5, 0.25} (1 = round 1).
- Same rule for RAW, OWN and FULL, so the physics comparison stays like for like. 4 new settings x 3 models = 12 runs (18 in total).
- Pick: the FULL setting with the highest 2002-2012 net Sharpe. Pass bar and test period unchanged.

## Freeze (after design round 2; 2013-2024 not run)
Pick by the stated rule: FULL, book Q0.5 (enter in the outer fifth, leave at the median). Design net Sharpe 1.23, alpha t 4.05, t over OWN 4.13.
Coefficients: `coefs.json`. 18 design runs were looked at. Diagnostics on the design years only, before the test: later execution, contribution
by fund, extreme discounts, fund types. They cannot change the pick, only stop the test if they expose a bug.

## Outcome of FULL Q0.5 on 2013-2024: FAIL (first look)
Net Sharpe 0.68, alpha t 1.69, t over OWN 0.32, stress negative; all four rules fail. Shuffled networks average 0.73, so WHICH peers does not matter
in this book. But the forces replicate: gross Sharpe 2.24 (design 2.32), peer t 6.9, rest t 7.6, inertia t -4.8.
Costs (1.9%/yr) and borrow (3%/yr) consume a 7%/yr gross return.

## Amendment 2: Onsager portfolio dynamics (design round 3, 1999-2012 only)
An overdamped system moves so as to minimize (rate of energy change + dissipation). Trading cost is dry (Coulomb) friction: linear in |dw|,
with the fund's own quoted half-spread + 5 bps as its friction coefficient. Each period the book solves

    minimize  w'Sw/2 - f'w + sum_i c_i |w_i - w_prev,i| / H + b sum_i max(-w_i, 0)

- f: spring forecast for the period; S: Ledoit-Wolf covariance of the past 252 daily midpoint returns; c_i: friction; b: borrow per period.
- H: how long the force lasts, H = 1 / (1 - rho), rho = period-to-period cross-sectional correlation of f on 1999-2012. Not tuned.
- Scaling w scales everything, so risk aversion drops out of the Sharpe ratio. There is no other free parameter.
- Two clocks: M = monthly as before (trade 3 days after month-end). W = weekly: NAV at least 3 trading days old, carried forward by the
  fund's return minus its peers' return since then; signal at the week's last close, trade at the next day's close.
- Runs: {M, W} x {OWN, FULL} = 4 (22 design runs in total). Pick: the FULL clock with the higher 2002-2012 net Sharpe.

## Second look at 2013-2024 and the final judge (2025-2026)
Because 2013-2024 has been seen once and motivated this change, the bar rises: net Sharpe >= 1.0; alpha t >= 2.5; both halves > 0;
stress (1.5x cost, 6% borrow, re-optimized) > 0; alpha over OWN t >= 2.
2025-2026 is pulled only after the freeze and run once: net return > 0 and net Sharpe >= 0.5 required. With under two years it can
reject the strategy but cannot prove it alone. Both must pass for "adequate".

## Freeze 2 (after design round 3; the friction-aware book has not been run on 2013-2024)
Design net Sharpe 2002-2012: OWN_M 1.55, FULL_M 1.63, OWN_W 1.22, FULL_W 1.39. Pick by the stated rule: FULL, clock M.
Coefficients, H and scale: `onsager_params.json`. Known weakness before the run: on the design years FULL_M adds only t = 1.03 over OWN_M.
Only the pick, its OWN control and the listed diagnostics are run on 2013-2024. The weekly clock is not.

## Outcome of FULL_M on 2013-2024: FAIL on rule 5 (second look)
Net Sharpe 1.11, alpha t 4.21, both halves and stress positive (rules 1-4 pass). Alpha over OWN t = 0.55, so the peer springs and inertia add nothing
that the two springs of the fund itself do not already give. (Against shuffled peers it does win: 1.11 vs mean 0.49, p = 0.027.)

## Amendment 3: new pick, declared AFTER seeing 2013-2024 (2025-2026 not pulled yet)
OWN_M: two springs (to NAV, to the fund's own usual discount), dry friction, monthly clock. Coefficients, H and scale stay as frozen on 1999-2012.
It was the control and is chosen because it scored better on 2013-2024 (net Sharpe 1.35). So 2013-2024 is no longer a clean test of it.
The clean test is 2025-2026, one run, bar unchanged from amendment 2: net return > 0 and net Sharpe >= 0.5. FULL_M is reported beside it.
- Physics rule for OWN_M: alpha over the textbook discount sort without physics (RAW, top minus bottom fifth, monthly) + factors, t >= 2, on 2013-2024.
- 2025 prices and quotes: CRSP daily v2. 2026: Compustat daily closes with total-return factors (CRSP ends 2025-12); half-spread = the fund's 2025 median.
- Everything else (universe, 3-day delay, 5 bps + half-spread, 3% borrow) unchanged. Leak audits on 2013-2024 are run first and cannot change the pick.

## 2025-2026 run: data handling fixed before the pull
- CRSP v2 rows through 2025-12-31: same columns; a delisting row's return is applied on its date. New funds enter through `securitysubtype = 'CEF'`.
- Compustat daily closes for 2026 (no quotes): total return = change in price / adjustment factor x total-return factor. Funds that stop trading leave at the last price.
- The Compustat return series is checked against CRSP on 2025 first. If the median fund correlation is below 0.95, 2026 is dropped and 2025 alone is judged.
- First entry after 2025-01-01, last holding period that ends by the latest price date. Positions are warmed up from mid-2024 as in every earlier run.
