# Negative damping into the close. Rules fixed before any return was computed (2026-12-31)

Twenty-second idea. The user requires that it passes the project's metrics and is novel as far as I know.

## Idea
Put the project's damped-oscillator question to one trading day: does a move keep going or fade in the last half hour? Funds and option dealers who must rebalance before the close buy what has risen and sell what has fallen: a push
in the direction of the move, that is, negative damping. This acts on the market as a whole. A gap between one fund and its peers has no such forced buyer and should fade: positive damping. So the same day's move is split into the
common mode of the fund network and the peer gap, each with its own damping, and both dampings may change with how hot the market is.

Known already: the last half hour of the index follows the day's move (Gao, Han, Li, Zhou 2018; Baltussen, Da, Lammers, Martens 2021, who tie it to hedging). New, as far as I know, and to be checked by search before any claim: the split
into a common mode that is pushed and peer gaps that are damped, estimated together across a fund network and traded as one book.

## Data
WRDS TAQ national best bid and offer for 38 US-listed funds, sampled at half-hour marks. The signal uses the last quote before 15:29. A trade at 15:30 pays the ask or gets the bid of the last quote before 15:30, and leaves at the bid
or ask of the last quote before 16:00. A further 0.2 bp a side for fees. Splits and dividends from CRSP. Design 2004-2012; test 2013-2024; 2025 held back. No intraday data were used in this project before.
A fund is traded on a day if it has both quotes, a spread of at most 5 bps at the signal, and 60 earlier days. Half days (no quotes after 13:15) are skipped.

## Model
For fund i: x = day's move since the last close over its 60-day volatility; v = the part of it from 15:00 to 15:29. First eigenvector of the 120-day correlation of the equity funds gives the common mode; the rest is the gap. Heat h = log of
20-day over 250-day volatility of the common mode. Regressors: common x, common v, gap x, gap v, and each times h. Outcome: 15:30-16:00 mid return over its own 60-day volatility. Pooled ridge over all equity funds, refitted each January on all
earlier days, first forecasts 2006. Bond, gold, oil and currency funds use only their own x and v (and heat), in a second pooled fit.
Book: exact cost-aware step on the 120-day covariance of last-half-hour returns (shrunk 30% to its diagonal), flat every night. Reported at 10% yearly volatility.

## Comparisons
PLAIN: equal risk in SPY, QQQ, IWM in the direction of the day's move, no fitting. MODE: only the common terms. GAP: only the gap terms.

## Bar
Design screen 2006-2012, FULL: net Sharpe >= 1, alpha t >= 2 (five factors, momentum, reversal and the market's own daily return; Newey-West), net return > 0 in 2006-2009 and in 2010-2012. At most two design rounds.
Test 2013-2024, one run: the same, plus net return > 0 with all trading costs doubled, and Deflated Sharpe >= 0.95 counting 61 strategies. Then 2025 once: return > 0, Sharpe >= 0.5.

## Design round 1 (2006-2012): FAIL
FULL net Sharpe 0.04 (gross 1.30), MODE 0.09, GAP -0.26, NOHEAT (no heat terms) 0.64 (gross 1.62, alpha t 1.54), PLAIN 0.42 (gross 1.49). The signs are as expected: the common move goes on (+0.19), the gap fades (-0.06). Crossing the spread twice costs 10-13% a
year at 10% volatility. The heat terms change sign from fit to fit: noise.

## Round 2, the last (written before it was run)
- No heat terms.
- Exit in the closing auction instead of at the bid or ask: a market-on-close order pays no spread. Exit price = 16:00 midquote, with 0.5 bp for fees and slippage. Entry still pays the ask or gets the bid plus 0.2 bp.
- Everything else, and the bar, unchanged. The doubled-cost case doubles all of this.

## Round 2 result (2006-2012): design bar met
FULL net Sharpe 1.02, alpha t 2.46, both halves positive, doubled costs 0.37. MODE 0.88, GAP 0.78, PLAIN 0.67. It has earned its one run on 2013-2024. That run waits: candidate 24 goes first, and this one is held in reserve so that later years are not spent without need.

## Frozen for the test (written before any quote or fund return after 2012 was read for this idea; candidate 24 has meanwhile failed its own test on SPY, IEF and TLT)
- One run of FULL, round 2 version, on January 2013 - December 2024: same funds, model, refit rule (each January on all earlier days from 2004), costs and exit in the closing auction.
- The lower of daily and monthly Sharpe must be at least 1. Alpha t >= 2, 2013-2018 and 2019-2024 positive, doubled costs positive, Deflated Sharpe >= 0.95 with 63 strategies on monthly returns.
- Quotes are pulled only for the minutes the rules use. Reported beside it: MODE, GAP, PLAIN. If it passes: 2025 once, return > 0 and Sharpe >= 0.5.
Frozen code: close.py 15d3076cc070fd2f, run.py a67f2931eeeaa9fc.

## Outcome on 2013-2024, one run: FAIL
Net Sharpe 0.49 (monthly 0.50), alpha t 1.34, both halves positive (9.1% and 0.7% a year at 10% volatility), doubled costs 0.01, Deflated Sharpe 0.20. Closed. 2025 is not opened.
