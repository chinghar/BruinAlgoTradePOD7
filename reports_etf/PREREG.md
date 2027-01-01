# Do peer gaps ring or fade where friction is nearly zero? The ETF network. Rules fixed before any ETF return was computed (2026-12-31)

## Idea
The proposal's question on the cheapest instruments there are. Sector, country, style, bond and commodity ETFs are oscillators on a network of co-moving funds. The impulse response of a gap to the neighbours is measured
over horizons from a day to a year (fade, ring, wave), and traded with the friction step. Stock-level gaps died from costs of 10-30 bps; liquid ETFs cost 1-3 bps and hold large amounts.

## Data
CRSP daily, share code 73. 1998-2012 for design. 2013-2024 is the test and is not pulled before the stop bar is met; 2025 held back. ETF returns were never used in this project.
Universe each day: 252 days of history, 60-day median volume >= $10 million a day, 60-day median half-spread <= 10 bps, price >= $5, volatility > 2% a year; no leveraged, inverse or volatility products (by name). At least 15 funds.

## Signals (10)
z(window) = midpoint return over the window / (60-day volatility x root of its length), clipped at +-3. Windows in days, not overlapping: 1, 2-5, 6-21, 22-63, 64-252.
Neighbours: 10 funds with the highest correlation of daily returns over 60 days after removing the average fund. gap = own z minus neighbours' mean z. wave = neighbours' mean z minus the mean of all funds.
Response: pooled OLS of the next holding-day return / volatility, demeaned across funds, clipped at +-5, days weighted equally with a five-year half-life, refitted monthly on past data from January 2001.
RAW, beside it: own z minus the mean of all funds, no network.

## Book
Signal at the close of t, trade at the opening of t+1, hold from opening to opening. min w'Sw/2 - f'w + sum c|w - w_prev| / T + borrow; S: three principal components of 60 days plus specific variance.
Costs per side: twice the 60-day median closing half-spread (openings are wider) plus 1 bp. Shorts pay 1% a year. Stress: costs doubled, 2% borrow. Scaled to 10% volatility; capital earns T-bills.

## Steps
Monthly sums; alpha on FF5 + Mom + ST_Rev + the average ETF, Newey-West 6.
1. Design, book 2004-2012, at most 2 rounds. Go on only if FULL has net Sharpe >= 1, alpha t >= 2, stress return > 0.
2. One run on 2013-2024. Pass bar, all required: net Sharpe >= 1; alpha t >= 2; return > 0 in 2013-2018 and 2019-2024; stress return > 0; Deflated Sharpe >= 0.95 counting 50 strategies.
3. If 2 passes: one run on 2025: return > 0 and Sharpe >= 0.5.
FULL against RAW is reported. New, as far as I know: the measured gap-and-wave response on an ETF network with a friction step. ETF momentum and reversal are known. Nineteenth candidate of this search.

## Amendment 0 (before any return was computed)
8% of fund-days have no opening price. There the close-to-close return is used. A fund counts as delisted only if it has no closing return either.

## Amendment 1 (counts only, before any return was computed)
Fifteen funds qualify first in October 2003, because spreads were wider before. First fit in January 2005, book 2005-2012 instead of 2004-2012.

## Design result (book 2005-2012): FAIL. Dropped, 2013+ not pulled
FULL net Sharpe -1.06 (gross 0.58, costs 19% a year), alpha t -3.60, negative every year; worse than RAW (t -2.69). RAW -1.01. The responses change sign between refits: there is no stable ring or fade here.
