# Closing-auction kicks: results

## Version 1: FAIL (2026-12-31)
Frozen rules in `PREREG.md`, one run of the screen on 2013-2024 (ten seconds of random news instead of the real quotes of 15:59:50), logged in `trials.jsonl`.

| 2013-2024, $50 million | Result | Needed | |
|---|---|---|---|
| Net Sharpe, daily / monthly / Lo-adjusted | 1.22 / 0.79 / 0.74 | 1 | fail |
| Alpha t | 3.02 | 2 | pass |
| Net return before and after the end of 2018 | 4.4% / 7.8% a year | above 0 | pass |
| Net Sharpe at doubled costs (lowest) | 0.27 | above 0 | pass |
| Against own kick only | 0.74 against 0.51 | higher | pass |
| Deflated Sharpe | 0.67 | 0.95 | fail |

The second test run (real quotes) was therefore not made with these rules.

What went wrong, seen afterwards: every one of the 12 years earned money after costs, but the book let its risk grow in a crisis. March 2020 alone earned 24.6% and the year had 11.6% volatility against 2 to 4% in most others. That one good month lowers the monthly Sharpe. Scaling the same daily results to equal risk would give about 1.6 daily and 1.5 monthly. This is a look at used data, not a result.
The edge also got thinner: net Sharpe 0.56, 1.38, 0.64 and 0.08 in 2021 to 2024.

## Version 2: PASS (2026-12-31)
Rules frozen in `PREREG2.md` before any run on 2013-2024. Each run was made once, behind a lock, and is logged in `trials.jsonl`.

| Both groups, $50 million, after all costs | Needed | Screen 2013-2024, random ten-second news | Test 2013-2024, real quotes of 15:59:50 on all 2,994 days |
|---|---|---|---|
| Net Sharpe, daily / monthly / Lo-adjusted | 1 | 1.23 / 1.28 / 1.25 | 1.17 / 1.28 / 1.48 |
| Alpha t | 2 | 4.42 | 4.08 |
| Return a year to the end of 2018 / after | above 0 | 8.6% / 8.7% | 8.8% / 7.8% |
| Doubled costs, lowest Sharpe | above 0 | 0.38 | 0.34 |
| Own kick only (PLAIN), lowest Sharpe | below FULL | 0.67 | 0.83 |
| Deflated Sharpe, 120 strategies | 0.95 | 0.992 | 0.965 |
| Others alone: net Sharpe, alpha t | 0.5, 2 | 1.20, 4.27 | 1.20, 4.01 |

| Held back, January 2025 to December 2026, one run | Needed | Result |
|---|---|---|
| Return a year | above 0 | 13.7%, volatility 8.1%, worst drawdown 8.1% |
| Net Sharpe, daily / monthly / Lo-adjusted | 0.5 | 1.68 / 1.47 / 2.20 |

| Year | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Return, % | 8.4 | 10.2 | 4.9 | 10.9 | 7.4 | 10.9 | 4.0 | 13.5 | 20.5 | 7.8 | 1.7 | -1.0 | 7.8 | 19.6 |
| Volatility, % | 2.4 | 3.0 | 3.2 | 3.0 | 2.8 | 4.2 | 3.8 | 13.8 | 15.7 | 6.6 | 3.9 | 5.0 | 7.2 | 9.0 |
| Net Sharpe | 3.46 | 3.37 | 1.53 | 3.64 | 2.65 | 2.59 | 1.06 | 0.98 | 1.30 | 1.19 | 0.44 | -0.20 | 1.08 | 2.18 |

Capital, test years then held-back years, daily net Sharpe: $10 million 1.50 and 2.07, $50 million 1.17 and 1.68, $250 million 1.02 and 1.50.

### How strong the evidence is
- US common stocks of 2013-2024 are a second look. Version 1 failed on them, and the first change in version 2 was chosen after seeing why. Alone they reach 0.96 daily, 1.04 monthly. The other group (funds, foreign and depositary shares, property trusts) and the years 2025-2026 were first looks.
- The Deflated Sharpe stays at 0.95 or more up to a count of 197 strategies. The bar counted 120. About a dozen other ideas were screened while version 2 waited for its quotes, all on 2004-2012 only.
- The edge faded after 2020. 2023 was weak and 2024 lost 1.0%. 2025 and 2026 were good again. Two years cannot show whether that lasts.
- Risk is uneven: volatility of 2 to 4% until 2019, 14 and 16% in 2020 and 2021, 4 to 9% since. Worst drawdown 19.1%, from 27 January to 18 March 2020.
- What physics adds over the known kick reversal (FULL regressed on PLAIN): 5.4% a year with t 3.3 in 2013-2024; 6.1% with t 1.2 in 2025-2026, which alone proves nothing; 5.5% with t 3.5 over all 14 years.
- The alpha t of 2.58 in 2025-2026 uses factor returns until 30 October 2026, the last ones published.

### Attacks (`scripts/kick/attack.py`), net Sharpe daily / monthly
| | 2013-2024 | 2025-2026 |
|---|---|---|
| As tested | 1.17 / 1.28 | 1.68 / 1.47 |
| Forecasts shuffled between stocks | -3.47 / -3.15 | -4.73 / -5.69 |
| Forecasts one day late | -0.15 / -0.20 | 0.10 / 0.09 |
| Signs turned | -2.82 / -2.78 | -4.15 / -3.26 |
| Fee 2 bp instead of 1 | 0.98 / 1.15 | 1.48 / 1.32 |
| Fee 4 bp | 0.87 / 1.07 | 1.17 / 1.11 |
| 200 most traded securities only | 1.16 / 1.42 | 1.70 / 1.60 |
| No month ends, no expiry days | 0.84 / 1.11 | 1.51 / 1.31 |
| Without the 20 best days (daily only) | 0.68 | -0.04 |
| Without 2020 (daily only) | 1.28 | |

60% of 5,189 securities made money in 2013-2024; the 20 best gave 21% of the profit. Before the hedge the long side earned $70.0 million and the short side lost $2.3 million.
The fee matters. The charge of 1 bp plus a quarter of a cent comes to $0.0072 to $0.0075 a share on average. The exchanges list $0.0011 to $0.0012 for late D orders (NYSE), $0.0011 for orders that trade only in the cross (Nasdaq) and $0.0010 (Arca); broker fees come on top.

### What it takes to trade it
- Orders that trade only in the auction. Dollars by exchange in 2013-2024 and 2025-2026: NYSE 72% and 74%, Nasdaq 15% and 16%, NYSE Arca 11% and 6%, Cboe BZX 0.4% and 2%, NYSE American 0.4% and 1%. NYSE takes D orders until 15:59:50, through a floor broker. Nasdaq takes imbalance-only orders until the cross; they cannot be priced better than the last quote. Arca takes on-close orders in the last minute if they offset the imbalance. Cboe BZX takes late limit-on-close orders, held to the last bid or offer. With the last-quote rule imposed on Nasdaq, Arca and BZX the book keeps 1.19 / 1.27 and 1.94 / 1.64.
- Plain resting limit orders are not good enough. On 60 sampled days of 2013-2024, 56% of the dollars would have been filled before the auction, at a cost of 2.6 bp per dollar traded; extra fills give back 1.3 bp. The net edge is 5.6 bp.
- A hedge after the fills. The market hedge is sized from fills known only after the auction. Without that (hedging only what was held before the auction) 2013-2024 falls to 0.75 / 0.57; 2025-2026 keeps 1.53 / 1.67. So the hedge was priced again with SPY's own quotes after the close, buying at the ask and selling at the bid (`hedge.py`): at 16:00:10, 16:01, 16:05 and 16:10 the result is 1.21, 1.19, 1.15, 1.09 daily in 2013-2024 and 1.70, 1.68, 1.69, 1.75 in 2025-2026.
- Both at once: hedge at 16:05 and 25 bp more on every exit without a usable auction print gives 1.03 / 1.14 and 1.47 / 1.29.
- Leverage and shorts. Long and short positions together average 1.3 times capital in 2013-2024 and 2.1 times in 2025-2026, half of it short, in about 1,200 and 1,800 names. The peak was 6.2 times, on 28 February 2020. Shorts are charged 0.5% a year. At 2% the result is 1.03 / 1.13 and 1.49 / 1.30, at 5% it is 0.75 / 0.82 and 1.10 / 0.96. Hard-to-borrow stocks are not charged more; GameStop and AMC were the two biggest losers ($2.4 and $1.5 million).
- Speed. With random news in the last seconds (`cutoff.py`), orders sent 20, 30 and 60 seconds before the close give 1.16, 0.98 and 0.73 in 2013-2024 and 0.70, 0.67 and 0.81 in 2025-2026.
- The same with real quotes, 2025-2026 only (`delay.py`; 2013-2024 not pulled): limits set from the quotes of 15:59:45 give 1.53 / 1.31, of 15:59:40 0.91 / 0.83, of 15:59:30 0.73 / 0.65 and of 15:59:00 0.49 / 0.44. NYSE's deadline is 15:59:50, so about five seconds are there to compute and send. Older quotes miss the bar of 1. The step between 15:59:40 and 15:59:45 is sharper than the quote moves explain (they grow smoothly), so part of it may be chance.

### Checks
- Rebuilt from the list of positions and the raw files without the engine's functions (`rebuild.py`): costs $29.438 million against $29.439 million, net Sharpe 1.185 against 1.175 (correlation of daily returns 0.998) in 2013-2024; 1.675 against 1.682 in 2025-2026.
- Valued with exchange prints from TAQ alone instead of CRSP and Compustat returns (`prints.py`): 1.19 / 1.28 and 1.68 / 1.47. From quote midpoint to quote midpoint, so without the gain on the kick itself, only 0.33 and 0.57 are left: the profit is mostly the kick coming back.
- A bug the rebuild found: nine securities that moved their seat abroad left the common-stock file, and the engine kept their positions open at zero return (on average $0.07 million, 0.1% of the book, 2013-2024 only). Closing them gives 1.178 instead of 1.177. The engine was not changed.
- Changes after the freeze: the data path for 2025-2026 in `kick.py`, `run.py` and `run2.py`. The rule is the same: today's code reproduces the design run of the frozen code exactly (18 books, 1,760 days, same file hash).
- One held-back day has no quotes (24 February 2026, table missing at the source). The engine treated every stock as gone, sold $96 million of the $160 million of positions at that close and built the book up again over the following days. That is the result as run.

### Added later, while writing the paper (`paper4/`): the pull has weakened
Measured on common stocks against the 16:00 quotes (`describe.py`, tables in `checks/`). No rule was changed.
- Share of a kick left at the next close: 7% in 2006-2012, 18% in 2013-2024, 73% in 2025-2026 (standard errors 3, 4 and 10). It was also high in 2017 (71%) and 2022 (65%).
- The book still earned money in 2025-2026. Kicks above 25 bp were 6% of the dollars traded and brought 47% of the gain of the day's trades; smaller kicks earned 1.9 to 3.9 bp per dollar, no more than the cost of 4.0.
- So the held-back pass supports the trading rule. It is not evidence that the average kick still comes back.

### Novelty
Correction: [Jegadeesh and Wu (2022)](https://ideas.repec.org/a/eee/jfinec/v143y2022i3p1120-1139.html) already report that strategies on closing-auction impact and its reversal are profitable. Only the abstract could be read, so how they treat costs is unknown.
Known: closing prices stray from the last quotes and come back ([Bogousslavsky and Muravyev](https://www.aeaweb.org/conference/2021/preliminary/paper/H9T4hef7)); the day's returns reverse in the last half hour ([End-of-Day Reversal](https://www3.nd.edu/~zda/EOD.pdf)); graph Laplacians group stocks for statistical arbitrage ([example](https://ora.ox.ac.uk/objects/uuid:173a88b2-f00c-4346-8868-aabbd97ec8d7/files/dt722h970m)); peers' day and night returns spill over ([Decoding Momentum Spillover Effects](https://www.cambridge.org/core/journals/journal-of-financial-and-quantitative-analysis/article/decoding-momentum-spillover-effects/EB6BE5A096753108881E1514E54035DF)).
Not found in searches on 2026-12-31: a rule that trades closing-auction kicks as a damped spring on a peer network, with an elastic limit, a news filter and the auction's temperature as risk control, and that is tested after price impact. The parts are known; the combination and the costed test are what is new.

Order rules and fees: [NYSE D orders](https://www1.nyse.com/data-insights/getting-to-know-d-orders-a-unique-execution-tool-for-nyse-floor-brokers), [Nasdaq imbalance-only orders](https://www.govinfo.gov/content/pkg/FR-2019-03-18/pdf/2019-04945.pdf), [Arca Rule 7.35-E](https://www.sec.gov/files/rules/sro/nysearca/2025/34-103886-ex5.pdf), [Cboe auction process](https://cdn.cboe.com/resources/techspec/technical-specifications-cboe-titanium-u-s-equities-auction-process.md), [NYSE price list](https://www.nyse.com/markets/nyse/trading-info/fees), [Nasdaq price list](https://www.nasdaqtrader.com/Trader.aspx?id=PriceListTrading2), [Arca fees](https://www.nyse.com/publicdocs/nyse/markets/nyse-arca/NYSE_Arca_Marketplace_Fees.pdf).

No third version of this idea on 2013-2026: all of it has now been used.
