# Heat and quakes, version 2. Rules (written 2027-01-01, before the data below were pulled)

Version 1 (`PREREG.md`) was tested once on US common stocks, 2013-2024, front-month straddles. All four claims about the law held. The book made a net Sharpe of 1.51 (1.31 Lo-adjusted), alpha t 4.6, Deflated Sharpe 0.97, but lost 0.4% a year at doubled costs, so it failed one line of its bar. I promised no second version on those stocks and years, and keep that promise: version 2 is judged on securities the law has never seen.

## The same law, with constants from US common stocks only
The six forces of version 1, unchanged. Each January the constants are fitted on the US common stocks of the eight years before, and nowhere else. The new securities teach nothing.

## New securities
1. Europe: common stocks with options in OptionMetrics Europe, quotes from ticks, 2013 to December 2023 (the data end there). Austria, Belgium, France, Germany, Italy, the Netherlands, the Nordic countries, Spain, Switzerland, the United Kingdom. There are no report dates and no product network for these, so the two forces on reports are zero and a stock's own heat stands in for its peers'.
2. US others: every optionable US security that is not a common stock of a US company: exchange-traded funds, depositary shares, companies incorporated abroad, property trusts, 2013 to December 2024.
Neither group has been read after 2012 for any option study in this project.

## What changed in the trade. All of it chosen on 1998-2012
- Second monthly expiry instead of the front one (the quoted spread is a smaller part of the premium). Entry on every trading day of a cycle except the first.
- Hedge moved when delta has drifted by 0.4 instead of 0.2.
- Forecast times 0.8 instead of 0.6. In the design years the true slope of returns on forecasts was 0.65 to 0.85 in the US and 0.8 to 1.4 in Europe.
- Money follows opportunity. Position = edge over the expected cost, at most 5% of a side; the larger side is scaled to the smaller; a side holds at most one dollar of premium against 3.5 dollars of capital. Days with few chances stay mostly in cash. In version 1 a day with ten names got as much capital as a day with a hundred.
Costs as before: main half of the quoted half-spread plus 5 basis points on stock traded, doubled the full half-spread plus 10 basis points.

## Design result, new securities together, 2006-2012
Net Sharpe 3.53 by cycle, 2.04 Lo-adjusted; full half-spread 1.98; doubled costs 1.57, positive in every year; alpha t 6.6; PLAIN 2.11, KNOWN 1.94. Europe alone 2.68, US others alone 2.65. Version 1 lost about 1.8 points of Sharpe between design and test. I expect a similar loss here.

## Bar, one run, both groups in one book, expiries January 2013 to December 2024
Net Sharpe at least 1 (lower of cycle and Lo-adjusted); alpha t at least 2 (five factors, momentum, short-term reversal, the average straddle; Newey-West); both halves positive (border: end of 2018); doubled costs above 0; above PLAIN and KNOWN; Deflated Sharpe at least 0.95 counting 1,500 strategies and versions; each group alone above 0.
US common stocks are run through the same rule and printed. That is a second look and decides nothing.
Held back: expiries January to August 2025, all US securities, one run after a pass: return above 0 and net Sharpe at least 0.5.
No third version on any of these years.

## Claims about the law on the new securities, read once from the same data
The four of version 1: opposite halves (heat positive, squares negative, both |t| at least 2), release (shock memory priced with a positive sign or near zero, while the volatility that comes carries a negative one, and their difference has t of at least 2), cooling (straddles lose against the day's average in the first five days after a four-sd day, t at most -2, and less after 11 to 21 days), calm (above average after 250 days without a shock).
