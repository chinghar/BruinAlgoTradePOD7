# Heat and quakes in single-stock options. Rules (written 2027-01-01, before any test data was pulled)

## Idea
A stock's motion has two parts. Heat is the size of its usual daily move. It relaxes to the stock's own long-run level and is conducted between firms that sell similar products (the link to the project's first idea, heat diffusion on the product network). Quakes are sudden: earnings moves that come on schedule, and shocks that do not. After a quake the strain is released, so the stock soon moves almost as before. Option prices do not see the difference. They read total energy (squared moves), so they stay hot for weeks after a quake, and they react too little to a real change of heat.

Two claims follow.
1. A change in volatility is the sum of two halves that act in opposite directions on option returns: more heat means options are too cheap, more quakes means they are too dear. Mixed in one number, as in every study based on squared returns, the halves cancel.
2. Hedged straddles bought where the priced energy is below the law and sold where it is above earn more than they cost to trade.

## What is known already
Options are cheap when past volatility (from squares) is above implied volatility (Goyal and Saretto 2009). Options are dear after volatility has risen (Yan, thesis, 2023). Straddles gain around earnings (Gao, Xing, Zhang 2018). Aftershocks of volatility follow Omori's law in stocks (Lillo and Mantegna 2003; Petersen and others 2010). Three rounds of web search found no study that splits volatility into heat and quakes for option prices, none that measures option mispricing by days since a shock in single stocks, and none that trades on it after costs.

## Data
OptionMetrics closing quotes, front monthly expiry, absolute delta 0.3 to 0.7; CRSP daily returns; I/B/E/S report dates; TNIC product network (at least two years old at use). Test: expiries January 2013 to December 2024. Held back: expiries January to August 2025 (the option data end on 2025-08-29). Option quotes of the general cross-section after 2012 have not been read for this idea or an earlier one. Files of monthly quotes from 2013 on exist on disk from a study of takeover targets and of the index; they have not been opened for this.

## Universe and timing
US common stocks, price at least $10, one straddle a stock (strike nearest to the close, within 5%), half-spread at most 12.5% of the premium. Entry days: every trading day from the second day after a monthly expiry up to eight trading days before the next. All inputs are those of the close before the entry day. Entry at the closing quotes. Hedge with the stock at the close, constant volatility equal to the entry implied volatility, moved only when delta has drifted by more than 0.2. Held to expiry.

## Law (six forces, all measured against the day's average stock)
1. Budget: log of expected over priced volatility. Expected energy = heat forecast for the days without a report + the stock's usual earnings move squared if a report is expected before expiry (one year after last year's date). Heat forecast: regression of the realised volatility of past windows on own heat over 21, 63 and 252 days and peers' heat over 21 and 63 days. Heat is the mean absolute daily move with report days left out. No option price enters the forecast. Clipped to [-0.8, 0.25].
2. Shock memory: moves beyond three daily standard deviations, fading with a ten-day time constant, log(1 + sum), at most 1.5.
3. Report expected before expiry (0/1).
4. No report expected within 60 days (0/1).
5. Fall: size of the past month's price fall, at most 0.4.
6. Far: size of the past year's price change, at most 1.
Every January all constants are refitted by least squares on the cycles that expired in the eight years before. Return clipped to [-1, 2] in the fit only.

## Book
Forecast times 0.6. Trade only if it exceeds the straddle's own expected cost; size in proportion to the excess. Each entry day gets an equal share of the capital and holds one dollar of premium bought and one sold, at most 5% of a side in one name, at least five names a side. Capital is the premium bought plus 20% of the stock value behind the straddles sold. Main cost: half of the quoted half-spread on both legs (Muravyev and Pearson 2020) plus 5 basis points on the stock traded. Doubled cost: the full half-spread plus 10 basis points.

## Design, 1998-2012 (constants walked forward, 2003-2012)
Net Sharpe 3.32 by cycle, 2.33 Lo-adjusted; full half-spread 2.04; doubled costs 1.75; alpha t 9.7; every year positive; worst drawdown 7% of capital. Gap by 252-day squares alone (PLAIN): -0.79. All published predictors from squares together (KNOWN: gaps at three spans, implied level, month's and year's return): -0.30. The design years were used to choose the forces, so these numbers flatter the law. The weight of the budget fell from 0.50 in 2003 to 0.20 in 2012: the market is learning. I expect less after 2012.

## Bar, one run on 2013-2024
Net Sharpe at least 1 (lower of cycle and Lo-adjusted); alpha t at least 2 (five factors, momentum, short-term reversal and the average straddle; Newey-West); both halves positive (border: end of 2018); doubled costs above 0; LAW above PLAIN and above KNOWN; Deflated Sharpe at least 0.95 counting 1,400 strategies and versions tried in the whole project.
If it passes, one run on the held-back cycles of 2025: return above 0 and net Sharpe at least 0.5. Eight cycles are few; this can only catch a collapse.
No second version on these years.

## Claims about the law itself, read once from the same test data
A. Opposite halves: with the change of heat (21 against 252 days) and the change of squares in one regression, heat is positive and squares negative, both with |t| of at least 2.
B. Release: shock memory enters priced volatility with a positive sign (t at least 2), and the volatility that comes with a coefficient at most a third as large (or negative).
C. Cooling: straddles lose against the day's average in the first five days after a four-sd day (t at most -2), and less after 11 to 21 days, and less again after 22 to 42.
D. Calm: stocks without a four-sd day for 250 days beat the average.
