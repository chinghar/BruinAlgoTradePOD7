# Do the network's slow modes ring? Rules fixed before the run (2026-12-31)

## Idea
The proposal writes returns as damped oscillators on a network. In such a system the motion splits into normal modes. Single gaps are high modes: small, fast, heavily damped, and every test here found that costs eat
them. The few lowest modes carry most of the energy, move slowly and need little trading. If they are underdamped, motion goes on (inertia) and following it pays. Tested on the coin network, where the modes are
strongest: is the motion of the first three collective modes persistent?

## Data and universe
As in reports_coins/PREREG.md, but 84 days of history. Design 2020-2022. Test 2023-2025: coin price direction in those years has not been read (hedged funding returns of 2023-2024 have). 2026 held back.

## Rules (nothing is fitted)
- Each day at 00:00 UTC: modes = first three eigenvectors of the correlation matrix of 60 days of 8-hour returns. Mode portfolio: eigenvector / volatility, scaled to unit volatility with the same 60 days.
- Motion of a mode: return of today's mode portfolio over the last 7, 28 and 84 days, each divided by its volatility over that time, clipped at +-2, averaged, divided by 2. This is the position in the mode, -1 to 1.
- Each mode gets 10% / root 3 yearly volatility at full position. Coin weights are the sum over modes. Traded at the close of the next bar, 08:00.
- Dry friction: a coin's position moves only if the change exceeds 10% of the average absolute position.
- Costs, funding, stress as in reports_coins. No scaling after the fact.
- PLAIN, beside it: only the first mode. That is close to ordinary trend following on the coin market.

## Steps
1. Design, July 2020 - December 2022, at most 2 rounds. Go on only if FULL has Sharpe and autocorrelation-robust Sharpe >= 1, alpha A t >= 2 or Sharpe >= 1.5, stress return > 0.
2. One run on 2023-2025. Pass bar, all required: both Sharpe ratios >= 1; alpha A t >= 2 (Bitcoin, equal-weighted coins, FF5 + Mom + ST_Rev; Newey-West 14 lags); return > 0 in 2023-01..2024-06 and
   2024-07..2025-12; stress return > 0; Deflated Sharpe >= 0.95 counting 50 strategies.
3. If 2 passes: one run on 2026: return > 0 and Sharpe >= 0.5.
Known: trend following, also in crypto. New, as far as I know: applying it to the normal modes of the coin network instead of to coins. FULL against PLAIN is reported. Twentieth candidate of this search.
2020-2022 held one of the largest trends ever seen, so the design screen is flattered.

## Design result (July 2020 - December 2022): FAIL. Dropped, 2023+ not read
FULL net Sharpe 0.34, robust 0.43, alpha A t 0.46, stress -0.04. PLAIN (first mode only) 0.39. No use of a second round: nothing here was fitted, so changing the windows would only be tuning.
