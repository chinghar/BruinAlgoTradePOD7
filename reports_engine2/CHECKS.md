# Two checks of the pass (idea 30). Rules fixed before computing anything (2026-12-31)

The strategy does not change: same signals, same numbers, same trades. All foreign data were already used, so nothing here is new evidence for the strategy; the checks can only confirm it or bring it down.

## Check 1: independent rebuild
- New code in `scripts/engine2/rebuild.py`, from the raw price files, including the US teaching. It imports nothing from `src/netspec`.
- It works like a live system: prices arrive one auction at a time and are stored; a decision can only read what has arrived. It cannot look ahead by construction. It uses a different optimizer (ADMM instead of FISTA).
- It agrees with the original if, in both periods, daily net returns of the four markets together have a correlation of at least 0.99 and the net Sharpe differs by at most 0.1. Otherwise the cause is found and reported.
- Then three things the original glossed over, each switched on alone and all together:
  a. Orders are fixed in shares before the auction, at the last known price. (The original sizes them at the auction price itself.)
  b. The main listing of a company, and whether it is followed at all, is decided from earlier volume only. (The original used volume over the whole sample and the calendar year.)
  c. A held stock whose prices stop is sold at its last price with a 30% loss if held long, and a 30% loss if held short. (The original closed it at no gain and no loss.)

## Check 2: realistic costs, charged on the trades of the rebuild
Per trade, on the traded amount: fee + tick + impact. Per night: financing and dividend tax.

| | light | central | harsh |
|---|---|---|---|
| Fee, commission and exchange, bps | 0.5 | 1.0 | 2.0 |
| Tick, share of one tick paid | 0 | 1/4 | 1/2 |
| Impact at the close, times daily volatility times root of (trade / daily volume) | 0.5 | 1.0 | 1.5 |
| Impact at the open, same formula | 1.0 | 2.0 | 3.0 |
| Yearly cost on overnight longs / shorts | 0.25% / 0.5% | 0.5% / 0.5% | 1% / 1% |
| Tax lost on dividends received | 15% | 15% | 15% |

- Impact: a US study finds 17.7 bps for an order of 1% of daily volume in closing auctions under the square-root rule, which is about 1.0 times daily volatility times the root. An industry estimate puts trading near the open at about twice the cost of trading near the close. Fees are my assumption for an institution; no public figure was found.
- Tick: the smallest gap between any two different prices of the stock in the last 21 days. Volatility and volume: last 21 days, known before the trade.
- Capital: 10, 50, 100, 250, 500 million dollars, with the book at 10% volatility.
- **The pass survives if, in the central case at $50 million, 2020-2024 has net Sharpe >= 1 daily and monthly, alpha t >= 2 and a positive return in both halves, and 2025-2026 has net Sharpe >= 0.5.** The other cells are reported whatever they show.

Added after seeing check 2 fail at $50 million (it cannot change that verdict): the same costs for books from $30 thousand to $50 million, with a minimum of $1 per order, under four impact models: none; linear, 2.35 bps per 1% of daily volume at the close and twice that at the open (the kinder published estimate); the light and the central square-root rule. Fees, tick, financing and tax as in the central case.

## Outcome of check 1: the rebuild agrees
| Net Sharpe, daily / monthly | 2020-2024 | 2025-2026 |
|---|---|---|
| Original | 3.96 / 2.52 | 2.58 / 2.76 |
| Rebuild (correlation of daily returns 0.9993 and 0.9997) | 3.94 / 2.50 | 2.57 / 2.74 |
| a. orders fixed before the auction | 3.96 / 2.50 | 2.56 / 2.71 |
| b. listing chosen from earlier volume only | 3.94 / 2.47 | 2.55 / 2.70 |
| c. 30% loss on every held stock whose prices stop | 2.85 / 1.83 | 1.73 / 1.97 |
| a, b and c together | 3.50 / 2.16 | 1.73 / 1.85 |

- The first version of the rebuild disagreed. The fault was in the rebuild: its night rule learned from states that already held the night to be predicted. It was fixed after a part-by-part comparison with the original.
- Most stocks that "stopped" (449 in 2020-2024) were cut by the original's yearly volume filter, not lost. With variant b 138 remain.
- In variant b for 2025-2026, the added rows were at first one day longer than the main files, which made every holding stop on the last day. They were cut to the same last day and rerun.
- Outside check: monthly returns compounded from the daily files against the JKP monthly returns, 57,541 stock-months from 2019 to 2024: correlation 0.9997 Japan, 0.9992 Australia, 0.9998 Canada, 0.997 Europe (mixed currencies). JKP starts from the same Compustat source, so this checks splits and dividends, not the quotes themselves.
- Not independent: the same person wrote both versions, and both read the same price files.

## Outcome of check 2: the pass does NOT survive
At $50 million in the central case a dollar traded costs about 120 bps and earns 7.4 bps before costs. Net Sharpe is far below zero in both periods, in all four markets and in all three cases, light included. At $10 million it is also far below zero.
Reason: the book is concentrated. At $50 million it makes about 93 trades at an average opening, worth 0.3 to 1.0 million dollars each, 5 to 10% of a stock's daily volume on average by value. The engine was told a flat 8 bps for any size, so nothing kept it from large trades in small stocks.

Net Sharpe by size, lower of daily and monthly, central fees, $1 minimum per order (added afterwards):

| Capital | 2020-24, no impact | 2020-24, linear | 2020-24, light root | 2025-26, no impact | 2025-26, linear | 2025-26, light root |
|---|---|---|---|---|---|---|
| $100 thousand | 0.04 | 0.00 | -2.11 | -0.84 | -0.86 | -1.92 |
| $300 thousand | 1.68 | 1.61 | -1.03 | 1.26 | 1.19 | -0.68 |
| $1 million | 2.04 | 1.83 | -3.50 | 1.93 | 1.71 | -1.59 |
| $3 million | 2.10 | 1.42 | -6.83 | 2.05 | 1.40 | -3.94 |
| $10 million | 2.11 | -1.14 | -11.35 | 2.07 | -0.13 | -8.48 |

With variants a, b and c together, the linear column is 1.23, 1.47, 1.08 at 0.3, 1 and 3 million in 2020-2024, and 0.33, 0.89, 0.62 in 2025-2026. Under the square-root rules no size works.
Both impact rules come from US closing auctions. The true impact of small orders in these foreign auctions was not measured and cannot be with the data at hand.

Sources of the impact numbers, read as search summaries and not in full: 17.7 bps (square root) and 2.35 bps (linear) for 1% of daily volume, https://jfqa.org/wp-content/uploads/2026/01/25551_Price_Impact.pdf ; open against close, https://www.afme.eu/media/biknmw0j/euronextmhcpresponsefinalsubmitted.pdf

## Correction after reading the impact paper in full (2026-12-31)
Source: Goyal, Jegadeesh and Wu, "Price Impact in Closing Auctions, Opening Auctions, and Continuous Markets" (December 2025). The rules above relied on a search summary and misread it in one respect: 17.7 bps for 1% of daily volume is the mean over all US stocks and is raised by very small stocks; the median is 8.4. For stocks above the 20th NYSE size percentile the closing estimates are 7.4 (small) and 4.5 (large) on the NYSE, 12.5 and 10.2 on Nasdaq. Opening auctions are estimated too: 17.0 and 13.4 on the NYSE, 66 for large Nasdaq stocks. So the central rule is too harsh for these stocks, at the close above all.
The verdict of check 2 stays as registered. Added: the size table with the paper's own coefficients (its model B, which includes each stock's volatility), fixed before running: impact = (a + b x yearly volatility) x root of (trade / daily volume), in percent.

| | close a, b | open a, b |
|---|---|---|
| NYSE large | 0.16, 0.99 | 0.86, 1.51 |
| NYSE small | 0.20, 1.29 | 1.05, 1.49 |
| Nasdaq large | 0.67, 0.99 | 6.01, 1.51 |

Result, net Sharpe (lower of daily and monthly), central fees, as the original | with variants a, b, c:

| Capital | 2020-24, NYSE large | NYSE small | Nasdaq large | 2025-26, NYSE large | NYSE small | Nasdaq large |
|---|---|---|---|---|---|---|
| $300 thousand | 0.71 / 0.33 | 0.50 / 0.12 | -3.60 / -3.67 | 0.33 / -0.52 | 0.18 / -0.68 | -2.09 / -2.85 |
| $500 thousand | 0.69 / 0.32 | 0.40 / 0.04 | -4.64 / -4.82 | 0.46 / -0.36 | 0.27 / -0.55 | -2.62 / -3.33 |
| $1 million | 0.15 / -0.20 | -0.35 / -0.67 | -7.31 / -7.40 | 0.23 / -0.57 | -0.05 / -0.85 | -4.02 / -4.55 |
| $10 million | -6.06 / -6.21 | -7.41 / -7.53 | -17.54 / -17.55 | -3.26 / -3.86 | -4.10 / -4.65 | -14.68 / -14.70 |

So even with the lowest square-root estimates in that paper no size of the book reaches a net Sharpe of 1 in either period; the best is 0.71 at $300 thousand. Only the linear rule (2.35 bps, from Jegadeesh and Wu 2022) leaves a range of sizes above 1, and Goyal, Jegadeesh and Wu report that the linear rule understates impact in this range. Both papers use US auctions.
