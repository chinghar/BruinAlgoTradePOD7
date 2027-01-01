# The driven market: one relaxation law for scheduled flows. Rules fixed before any of these returns was computed (2026-12-31)

Twenty-fourth idea. The user requires that it passes the project's metrics and is novel as far as I know.

## Idea
The project asked how a market oscillator moves on its own. Some of the push comes from outside and on a known schedule: the Treasury must sell on announced days, and balanced funds must sell what has risen. Prices lean before the push and relax after it.
All such pushes get one impulse law, taken unchanged from candidate 10 of this project (fitted there on 1998-2012 auctions): force(t) = sign(t + 1/2 - A) exp(-|t + 1/2 - A| / 8 trading days), for a sale on day A.
1. Supply: every note and bond auction, spread along the curve by exp(-|ln m - ln m_a| / 0.35), acting on IEF (8.5 years) and TLT (26 years).
2. Calendar: a 60/40 stock-bond fund set to 60/40 at each month end and left alone. Its overweight today is the sale expected at the month end A. Before A the books lean with the sale, after A they lean against it, 10 trading days each way.
3. Stick-slip: a population of 60/40 funds with dry friction, tolerance 0 to 2.5% in steps of 0.1%. Each lets its weight drift until the tolerance is broken, then slips back at the close. The population's mean overweight is the sale expected next day.
In 2 and 3 a sale of stocks is a purchase of bonds: SPY against IEF, equal risk in each leg.
Known already: the auction cycle (Lou, Yan, Zhang 2013), rebalancing pressure (Harvey, Mazzoleni, Melone 2025, both rebalancing signals, 1997-2023, so the test years were seen by those authors). New, as far as I know: one relaxation law across flows,
relaxation after rebalancing, and all of it netted in one book.

## Data and trading
SPY, IEF, TLT. TAQ quotes: signal from the last quote before 15:29, trade at the bid or ask of the last quote before 16:00, plus 0.5 bp a side for fees and slippage. Positions are held to the next day's 16:00. Total returns from CRSP. Cash earns and margin pays the
T-bill rate; short positions pay 0.5% a year. Auction dates as in candidate 10. Design 2004-2012, test 2013-2024, 2025 held back.
Size: each signal is divided by its own past standard deviation (at least 250 days, limit 3), each leg by its 60-day volatility, and the three books enter with equal weight. No parameter is fitted. The book is scaled by its trailing 120-day covariance to 10% yearly volatility.

## Bar
Design 2005-2012: net Sharpe >= 1, alpha t >= 2 (five factors, momentum, reversal, and the returns of SPY, IEF and TLT; Newey-West), net return > 0 in 2005-2008 and in 2009-2012. One design round; there is nothing to tune.
Test 2013-2024, one run: the same with halves 2013-2018 and 2019-2024, net return > 0 with costs and borrow doubled, Deflated Sharpe >= 0.95 counting 63 strategies. Then 2025 once: return > 0, Sharpe >= 0.5.

Note before any return was computed: volatility funds were considered as a further market and set aside. They start in 2009-2011, which leaves too few design years.

## Design result (July 2005 - 2012): bar met in the only round
ALL: net Sharpe 1.58 (monthly 2.13), alpha t 4.57, both halves and every year positive, doubled costs 1.23. Alone: calendar 1.21 (alpha t 4.06), supply 1.05 (3.23), stick-slip 0.64 (1.03).
Not clean evidence: the impulse law of the supply book was fitted on auctions of 1998-2012, and the rebalancing effect was published with data to 2023.
A code fix came before this result: quote tables of different length crashed the first attempt before any number was printed.

## Frozen for the test (written before any quote, return or auction date after 2012 was pulled)
- One run of ALL on January 2013 - December 2024. No change to signals, kernel, weights, costs or universe. The three books stay in whatever they show; no re-weighting afterwards.
- Auction dates come from the first CRSP quote of each new 2-, 3-, 5-, 7-, 10- and 30-year issue plus the reopening rule, as in the design. The 20-year bond that returned in 2020, TIPS and floating-rate notes are left out: the design never saw them.
- Main Sharpe: monthly and daily are both reported; the lower one must be at least 1. Deflated Sharpe uses monthly returns and 63 strategies.
- Pass needs all of: Sharpe >= 1, alpha t >= 2, 2013-2018 and 2019-2024 positive, doubled costs and borrow positive, Deflated Sharpe >= 0.95.
- Reported beside it: each book alone, and the same book traded one day late.
- If it passes: 2025 once, return > 0 and Sharpe >= 0.5.

## Before the test: data route checked, one bug fixed (no data after 2012 read yet)
The narrow puller used for the test was run on 2004-2012 first. It gives net Sharpe 1.609 on both the old and the new data. The design run had printed 1.575 because auctions of 2002-2003 were all placed on the first day of the sample; the calendar function now drops them.
Six of 445 auction dates differ by one day between the two routes, around bond-market holidays. Traded one day late, the design book has net Sharpe about 0.55: the timing matters. The test starts its signals in 2004 so that every past-only scale is warm by 2013.
Frozen code: driven.py c3e68a00ab3a8bea, run.py 605657f2eac9565a.

## Test result (2013-2024, one run, frozen code): FAIL. Closed
ALL: net Sharpe 0.54 daily, 0.63 monthly (needed 1); alpha t 2.04; 2013-2018 +4.7% and 2019-2024 +6.1% a year at 10% volatility; doubled costs 0.31; Deflated Sharpe 0.42 at 63 strategies (needed 0.95); worst drawdown -23%; ten of twelve years positive.
Alone: calendar 0.34, stick-slip 0.00, supply 0.47. One day late the book loses money (-0.43). The flows still move prices, at about a third of their earlier strength.
2025 was not run. No re-weighting, no sub-book is taken forward. SPY, IEF and TLT returns and auction dates of 2013-2024 are now used for this kind of signal.
