# Creep of dividend futures (idea 33): results

**Verdict: FAIL (2027-01-01). The law holds on unseen years, the trade does not pay.** Rules in `PREREG.md`, one run on 2013-2020 (`test.log`). Held-back years (2021 to February 2023) were not pulled, because the test failed.

Idea: Euro Stoxx 50 dividend futures behave like a viscoelastic solid. They bend with the index on the day and creep the same way for some days after.

| | Design, 2009-03 to 2012 | Test, 2013-2020 | Needed | |
|---|---|---|---|---|
| Net Sharpe, daily / Lo-adjusted | 1.93 / 2.54 | 0.21 / 0.13 | 1 | **fail** |
| Alpha t | 3.7 | 0.8 | 2 | **fail** |
| Net return a year, first / second half | 26.8% / 15.2% | -3.4% / 6.3% | above 0 | **fail** |
| At doubled costs, return a year | 11.9% | -7.5% | above 0 | **fail** |
| Net Sharpe of TREND / LAST | 1.85 / -0.64 | 0.06 / -2.05 | below the law | pass |
| Deflated Sharpe, 1,570 trials | 0.80 | 0.001 | 0.95 | **fail** |
| One close later, net Sharpe | 1.10 | -0.55 | 0.5 | **fail** |

2020 alone made +33.9%; the other seven years together lost 22%.

## The law on 2013-2020
- The stored push forecasts the next day's hedged return: 11 basis points per standard deviation, t 3.7, with the strip's own trend in the same regression (own trend t 0.2). Design: 18 basis points, t 5.0.
- With a day skipped: 8 basis points, t 2.3.
- By year of the strip: t 3.4, 3.3 and 2.0. The third is 1.96 before rounding, just under the 2 that was asked for, so this claim fails by a hair.

So the creep is real but about 40% weaker than in the design years, and the costs take it. No second version on these years.
