# Do peer return gaps ring or fade? The coin network. Rules fixed before any coin return forecast was run (2026-12-31)

## Idea
The original question of this project in the market where friction is smallest compared with motion. A coin moves about 5% a day and costs 6-13 bps to trade; a US stock moves 2% and costs about as much.
Each coin is a damped oscillator tied to its neighbours. Its impulse response is measured: how much of a gap to the neighbours opened 1, 3, 7, 14 or 28 days ago comes back (fades), goes on
(inertia, rings), and how much of the neighbours' own motion arrives later (a wave). Funding is the outside force on the coin.

## Data
The Binance archive already downloaded (reports_perp/PREREG.md): 8-hour USDT perpetual prices, dollar volumes and funding, delisted coins included. Coin returns of 2020-2022 were seen only through the
hedged carry trade. 2023 and later have not been read. Design 2020-2022, test 2023-2025, 2026 held back.

## Universe, each day at 00:00 UTC
USDT perpetuals with a spot pair, 60 days of history, trailing 30-day median daily volume >= $10 million, no stablecoins. At least 15 coins.

## Signals (12, fixed here)
- z(L) = return over a window divided by the coin's 60-day volatility times the root of the window, clipped at +-3. Windows, not overlapping: last day, days 2-3, 4-7, 8-14, 15-28.
- Neighbours: the 10 coins with the highest correlation of 8-hour returns over 60 days after removing the market average, equal weights.
- gap(L) = z of the coin minus the mean z of its neighbours (Laplacian). wave(L) = mean z of the neighbours minus the mean z of all coins.
- x = funding of the last 7 days; v = its change from the week before. Both demeaned across coins, scaled by their cross-section deviation, clipped at +-3.
- Response: pooled OLS of the next day's return divided by volatility, demeaned across coins, clipped at +-5; days weighted equally with a one-year half-life. Refitted on the first day of each month on past
  data only, from 2020-03. So every forecast, also in the design years, is out of sample.
- RAW, reported beside it: z(L) minus the market mean, x, v, without a network.

## Book
- Perpetuals only, long and short, daily. Signal at 00:00, trade at the close of the next bar, 08:00. Longs pay funding, shorts receive it. Capital earns T-bills, so returns are excess returns.
- min w'Sw/2 - f'w + sum c|w - w_prev| / T. S: three principal components of 60 days of 8-hour returns plus coin-specific variance. T = 1 / (1 - persistence of past forecasts), refitted monthly.
  Risk aversion only scales the book.
- Costs per side: 5 bps fee plus 1 / 3 / 8 bps slippage for volume above $1 billion / $100 million / $10 million a day. Stress: doubled. A delisted position is closed at the last price at 1% extra.

## Measures
Daily excess returns, Sharpe x sqrt(365), and with an autocorrelation-robust variance (14 lags). Alpha regressions, Newey-West 14 lags:
- A: Bitcoin, equal-weighted coins, FF5 + Mom + ST_Rev.
- B (novelty): A plus the known coin factors from the same universe before costs, top minus bottom third: 28-day momentum, 1-day reversal, funding carry, volume (size), low volatility.

## Steps
1. Design: book on 2021-2022, at most 2 rounds. Go on only if FULL has both Sharpe ratios >= 1, alpha t (A) >= 2 or Sharpe >= 1.5 (two years are short), stress return > 0.
2. One run on 2023-2025. Pass bar, all required: both Sharpe ratios >= 1; alpha A t >= 2; alpha B t >= 2; return > 0 in 2023-01..2024-06 and 2024-07..2025-12; stress return > 0;
   Deflated Sharpe >= 0.95 counting 30 strategies.
3. If 2 passes: one run on 2026: return > 0 and Sharpe >= 0.5.
The physics rule is relaxed by the user: FULL against RAW is reported, not required.

## Honesty
Fifteenth candidate of this search. Crypto momentum, reversal and carry are published; rule B exists so that a repackaging of them fails. Exchange failure, a broken USDT peg, forced deleveraging and
access from the user's location are not in the numbers.

## Design round 1 (book 2021-2022): FAIL
FULL net Sharpe 0.00 (gross 1.20, costs 12% a year at 10% volatility), alpha A t -0.03, stress -0.74. RAW -0.08. Gaps go on for about a week (inertia), too weakly to pay for the trading.

## Amendment 1, round 2, the last one (2023+ not read)
- Specification error: the response was fitted to the price move only, but the book also pays or receives funding. The outcome is now the full profit of the position: price move minus funding paid.
  Nothing else changes.
- Stricter gate, set before this run: a plain funding carry factor had a gross Sharpe of 2.5 in these two years, so the fix may simply turn the book into the known carry trade. Continue only if alpha B is
  positive with t >= 1 as well (the test needs t >= 2).

## Design round 2: FAIL. Dropped, 2023+ not read
FULL net Sharpe 0.17, alpha A t 0.19, alpha B t -1.69, stress -0.65. Correcting the outcome moved the book toward funding carry, as feared, and it is still worse than the plain coin factors.
