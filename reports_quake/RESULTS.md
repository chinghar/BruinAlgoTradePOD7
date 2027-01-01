# Heat and quakes: results

Idea 32. A stock's motion is heat (its usual daily move, which relaxes and is shared with similar companies) plus quakes (reports and shocks, which release strain at once). Options price quakes as if they were heat. Traded with hedged straddles held to expiry. The full account is in `paper5/`.

## Version 1: FAIL (2027-01-01)
Front-month straddles on US common stocks. Rules in `PREREG.md`, one run on 2013-2024 (`test.log`).

| 2013-2024 | Result | Needed | |
|---|---|---|---|
| Net Sharpe, by cycle / Lo-adjusted | 1.51 / 1.31 | 1 | pass |
| Alpha t | 4.59 | 2 | pass |
| Net return before and after the end of 2018 | 21.9% / 11.1% a year | above 0 | pass |
| Return at doubled costs | -0.4% a year | above 0 | **fail** |
| Known predictors (KNOWN) | -0.23 | below | pass |
| Deflated Sharpe, 1,400 tried | 0.969 | 0.95 | pass |

The printout also says False for "above PLAIN and KNOWN". PLAIN found no straddle worth its cost and made no trade, so its Sharpe is undefined and the comparison comes out false. In substance one line failed.

## Version 2: PASS, after two repairs of the European stock prices (2027-01-01)
Same law. Constants only from US common stocks, longer options, sizes that follow the edge. Judged on securities the law had never seen: European stocks and US securities that are not common stocks of US companies. Rules in `PREREG2.md`, errors and repairs in `AMENDMENT2.md`.

| New securities, 2013-2024 | Needed | First run, wrong prices (`test2.log`) | After repair 1 (`repaired2_first.log`) | **Final, after repair 2 (`repaired2.log`)** |
|---|---|---|---|---|
| Net Sharpe, by cycle / Lo-adjusted | 1 | 2.42 / 1.32 | 2.54 / 1.70 | **2.35 / 1.63** |
| Alpha t | 2 | 5.95 | 6.84 | **6.13** |
| Return a year to the end of 2018 / after | above 0 | 47.0% / 15.2% | 19.9% / 12.3% | **20.4% / 9.6%** |
| Doubled costs: return, Sharpe | above 0 | 3.1%, 0.76 | 2.7%, 1.22 | **1.9%, 0.93** |
| PLAIN / KNOWN | below | 1.49 / 1.33 | 0.13 / 0.39 | **0.25 / 0.34** |
| Deflated Sharpe, 1,500 tried | 0.95 | 1.000 | 1.000 | **1.000** |
| Europe alone / US others alone | above 0 | 2.16 / 1.50 | 2.92 / 1.50 | **2.65 / 1.50** |

Return 15.0% a year on the capital of one cycle, 7.5% on all capital in use (two cycles are open at once). Volatility 6.4% and 3.2%, worst drawdown 5.5% of one cycle's capital.

| Year | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Return, % | 23.7 | 14.5 | 30.8 | 29.0 | 12.5 | 11.7 | 3.3 | 14.2 | 13.7 | 24.1 | 1.7 | 0.8 |
| At doubled costs, % | 6.2 | -1.9 | 6.0 | 4.9 | 2.2 | -0.7 | -1.4 | 0.8 | 2.2 | 4.7 | 0.6 | -0.5 |

| Held back, January to August 2025, all US securities, one run | Needed | Result |
|---|---|---|
| Return | above 0 | 9.1% in eight expiries, 0.4% at doubled costs |
| Net Sharpe | 0.5 | 1.37 |

### The law on new securities
- One cooling curve. After a day of more than four standard deviations a straddle loses about 6% of its price against the average. The loss fades with a time constant of 26 (4) trading days, the same within errors in US stocks, Europe and US others, before and after 2013. Options price the coming volatility 6.5% too high at first; this excess fades with 17 (1.7) days to zero (`collapse2.log`).
- Of four claims written down before, release and cooling hold clearly. "Opposite halves" only just holds (t 2.2 and -2.7), only in Europe, and did not hold before the second repair. "Calm" has the right sign, t 1.3.

### How strong the evidence is
- Not a clean first look: version 1 had used the same calendar years on other securities, and the European prices were repaired twice after results had been seen. Each repair was written down before its result.
- Liquidity is the weak spot. Net Sharpe 1.02 where both legs have 100 contracts of open interest, 1.31 where both traded that day. Capacity about $10 million.
- The costs are an assumption: half of the quoted half-spread. At the full half-spread the net Sharpe is 1.31 (1.04 Lo-adjusted).
- 2023 and 2024 earned almost nothing. European quotes end in February 2023. The weight of the energy budget fell from 0.206 to 0.127.
- The held-back pass rests on February 2025 (7.4 of 9.1 points).

### Checks
- `attacks2.py`: one more day of delay 2.28, without the ten best names 2.17, commission of $1.30 a straddle 2.04, no dividends 2.13, without the energy budget 1.21, without the shock memory 1.72, random forecasts -5.48.
- `rebuild2.py`: 400 random straddles rebuilt from raw files by separate code; 399 agree.
- `data2.py`: put-call parity and price paths after the repairs. No group of wrong prices is left that adds to the profit. Twelve US names disagree with their options on many days (hard to borrow, or wrong); together they cost the book 7.5 gross points.

- Hashes: `frozen2_repaired_first.sha256` lists `run2.py` and `AMENDMENT2.md` as they were before the held-back part was added. Those two versions were not committed. The other hash lists match the files of their commits.

### The four requirements
| Requirement | Verdict | Weakest point |
|---|---|---|
| Physics-based | Met. The law keeps heat, which relaxes, apart from quakes, which release strain. The cooling after a quake was written down before the test. | On new securities two of four claims are clear, one just holds, one is too weak. |
| Passes the metrics | Met. Every line of the bar, and the held-back check. | The test was repeated twice after data errors. Much of the profit sits in options that trade rarely. 1.9% a year at doubled costs. |
| Related to the original idea | Met, loosely. Heat also flows between companies with similar products, as in the first proposal. | That flow helps to forecast volatility but adds nothing to the profit. Europe has no such network. |
| Novel | Met in part. The law, the curve over days and the transfer between markets look new. | The direction of the effect after a shock was known. |

### Novelty
Known: options are too dear after large moves ([Choy and Wei 2023](https://papers.ssrn.com/abstract=3141970)) and after rises in volatility ([Yan](https://researchportal.hkust.edu.hk/en/studentTheses/overreaction-to-volatility-shock-and-option-returns/), [Baule and Wasielewski 2026](http://wp.lancs.ac.uk/fofi2026/files/2026/03/FoFI-2026-134-Niklas-Wasielewski.pdf)); the gap between past and implied volatility predicts option returns ([Goyal and Saretto 2009](https://www.erim.eur.nl/fileadmin/erim_content/documents/10)); jumps say little about later volatility ([Andersen, Bollerslev and Diebold 2007](https://www.nber.org/papers/w11775)); aftershocks follow Omori's law ([Lillo and Mantegna](https://arxiv.org/pdf/cond-mat/0111257v1), [Petersen and others](https://arxiv.org/pdf/1006.1882)).
Not found in searches on 2027-01-01: a law that splits motion into heat and quakes to price options, the error of single-stock options measured day by day after a shock, one time constant on two continents, and constants carried from US stocks to Europe and to funds without refitting. Only Baule and Wasielewski was read in full: US stocks, options sold on the day of the jump, before costs, no curve over later days. The others were read as abstracts or search summaries. Two could not be opened and may weaken the claim on the cooling curve: Yan may hold returns by horizon, and ["Volatility-decay risk premia"](https://cris.huji.ac.il/en/publications/volatility-decay-risk-premia/) (Journal of Derivatives 22, 2014, apparently on S&P 500 options) ties a straddle premium to jumps and, by a search summary, no longer finds it ten days after them.

No third version on any of these years.
