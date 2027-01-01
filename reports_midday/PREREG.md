# Peer gaps inside the day. Rules fixed before any return was computed (2026-12-31)

Twenty-third idea. The user requires that it passes the project's metrics and is novel as far as I know. It is the project's own question (do peer return gaps ring or fade?) asked at the scale of hours.

## Idea
By 13:00 a stock has moved overnight and through the morning. Take out what its closest peers did: the graph Laplacian of the peer network applied to today's moves. Forced and impatient trades leave such gaps, and they should fade by the close.
Many small, independent bets every day in the cheapest stocks to trade, flat every night.

## Data
WRDS intraday table: last national best bid and offer before 13:00 and before 16:00, first quote of the day (used as information only). CRSP for returns, splits and dividends. Design 2004-2012, test 2013-2024, 2025 held back.
Stocks: common shares on NYSE, AMEX, Nasdaq; price at least $5; median dollar volume over the 20 days before at least $100M; spread at 13:00 at most 6 bps; at least 200 of the past 250 daily returns.

## Model
Peers: the 10 stocks with the highest correlation of market-adjusted daily returns over the past 250 days, rebuilt each quarter. Moves, each over the stock's own 60-day volatility of that move: overnight, morning (open to 13:00),
yesterday's afternoon, the five days before today. For each: gap = own move minus the mean of the peers; tide = mean of the peers minus the mean of all stocks. Heat h = log of 20-day over 250-day market volatility.
Regressors: four gaps, four tides, and each times h. Outcome: 13:00-16:00 mid return minus the cross-section mean, over its 60-day volatility. Pooled ridge, refitted each January on all earlier days, first forecasts 2006.
Book: exact cost-aware step; risk from 10 principal components of the past 120 afternoons plus own variance; positions sum to about zero through the first component. Buy at the ask and sell at the bid at both ends, plus 0.5 bp a side for fees
and slippage. Flat every night. Reported at 10% yearly volatility.
Comparison: OWN, the same model with moves relative to the average of all stocks in place of the peer network.

## Bar
Design screen 2006-2012, FULL: net Sharpe >= 1, alpha t >= 2 (five factors, momentum, reversal, mean afternoon return of all stocks; Newey-West), net return > 0 in 2006-2009 and 2010-2012. At most two design rounds.
Test 2013-2024, one run: the same, plus net return > 0 with trading costs doubled, and Deflated Sharpe >= 0.95 counting 62 strategies. Then 2025 once: return > 0, Sharpe >= 0.5.

## Design result (2006-2012): FAIL. Dropped after one round, 2013 and later not read
FULL net Sharpe -0.05, alpha t -0.05, with doubled costs -1.64. OWN -0.05. Overnight and morning peer gaps do fade by the close (coefficients -0.02 and -0.04, gross Sharpe 1.49), but the fade is worth about what crossing the spread twice costs,
and most of the gain comes from 2010 (daily skewness 12: the flash crash of May 6). A second round would only tune this, so it was not used.
