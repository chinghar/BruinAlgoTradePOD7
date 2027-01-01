# Stick-slip springs: perpetual futures tied to spot in a network of coins. Rules fixed before any file was downloaded (2026-12-31)

## Idea
A perpetual future never expires. A funding payment every few hours pushes its price back to spot, so the gap x between the two has a restoring force written into the contract.
The exchange formula even has a dead zone (small gaps pay a constant rate), which is dry friction. Coins are oscillators coupled through traders who hold several of them.
Question as in the proposal: does a coin's gap ring, fade, or follow its neighbours? Trade: hold spot, short the perpetual, collect funding while the gap lasts. No coin price risk.
Known: the plain trade (He, Manela, Ross, von Wachter, arXiv 2212.06888), seen in search results only. The network of coins and the friction rule are the new part, as far as one search shows.

## Data
Binance public archive (data.binance.vision), monthly files: funding, 8-hour perpetual and spot prices, USDT pairs, delisted coins included. The user approved the download (up to 300 MB).
Files are stored by year. Design reads 2020-2022 only. Test 2023-2025. 2026 is held back.

## Universe (known at each decision)
Coins with a USDT perpetual and a USDT spot pair, 30 days of history in both, trailing 30-day median daily volume >= $10 million in both, |perpetual / spot - 1| < 10%. No stablecoins.

## States of coin i, Monday 00:00 UTC
x = funding of the last 7 days; g = mean gap (perpetual / spot - 1) of the last 3 days; v = x minus x a week earlier; n = neighbours' mean x minus own x (network Laplacian); nv = neighbours' mean v.
Neighbours: the 10 coins with the highest correlation of 8-hour gap changes over the last 60 days (market average gap change removed), equal weights.
Forecast of next week's pair profit (funding received plus gap change): pooled OLS on the design years, weeks weighted equally, outcome clipped at +-5%, then frozen.
- FULL: x, g, v, n, nv.  OWN: x, g, v.  PLAIN: next week's funding = last week's funding, no fitting (the known carry trade).

## Book
- Spot is paid in full and the short needs margin: capital = 1.5 x pair notional. T-bill interest is charged on all capital in use; idle capital earns zero excess.
- At most 5% of capital per coin, at most 2/3 of capital in total. Only spot long / perpetual short, so no coin has to be borrowed.
- Stick-slip rule = exact solution of: max sum f w - sum c |w - w_prev| / T under these limits. A position moves only if the force beats friction. T = 1 / (1 - weekly persistence of the forecast).
- Trades happen 8 hours after the signal, at the close of the next bar. Delisted pairs are closed at the last price at 1% extra cost.
- Costs, one way for the pair: fees 15 bps (spot 10, perpetual 5) plus slippage on each of two legs of 1 / 3 / 8 bps for perpetual volume above $1 billion / $100 million / $10 million a day. Stress: everything doubled.

## Measures
Weekly excess returns on capital. Sharpe x sqrt(52), and a second Sharpe with an autocorrelation-robust variance (12 lags), because carry returns are smooth. Alpha on: Bitcoin, equal-weighted coins,
FF5 + Mom + ST_Rev, weekly, Newey-West 12 lags.

## Steps
1. Design 2020-2022, at most 2 rounds. Go on only if FULL has both Sharpe ratios >= 1, alpha t >= 2, stress return > 0, and alpha over PLAIN with t >= 2.
2. One run on 2023-2025. Pass bar, all required: both Sharpe ratios >= 1; alpha t >= 2; return > 0 in 2023-01..2024-06 and 2024-07..2025-12; stress return > 0; Deflated Sharpe >= 0.95 counting 25 strategies;
   novelty: alpha over PLAIN with t >= 2 (without it this is the known trade).
3. If 2 passes: one run on 2026: return > 0 and Sharpe >= 0.5.

## What the numbers cannot show
The exchange itself can fail, freeze withdrawals or liquidate a leg; USDT can lose its peg. The report gives the yearly chance of a total loss at which the profit is gone.
This exchange's live service is closed to the user's location, so real trading needs another venue with its own gaps and fees. Fourteenth candidate of this search.

## Design result, round 1 (2020-2022): FAIL. Dropped, round 2 not used, 2023+ not read
FULL: Sharpe 2.08, autocorrelation-robust Sharpe 0.90 (needed 1), alpha t 1.65 (needed 2), alpha over PLAIN t -1.18 (needed 2). PLAIN itself: 2.22, 0.96, alpha t 1.79.
25.5 of about 29 points of FULL's profit came in the first half of 2021; 2022 lost money after T-bill interest. The neighbours added nothing even in sample (t 1.3 and 1.5), so a second
round could not plausibly make this more than the known trade.
