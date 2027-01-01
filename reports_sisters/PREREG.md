# Sister springs: preferred shares of the same issuer. Rules fixed before any return was computed (2026-12-31)

Twenty-seventh idea (strategy 67 in the count for the Deflated Sharpe). Must pass the project's metrics and be novel as far as I know.

## Idea
A large issuer (a bank, a REIT, a utility) has several preferred series on the exchange. They pay from the same pocket, rank the same and differ mostly in coupon and call date. Small investors and monthly rebalanced funds trade them one series at a time,
and few professionals bother with a market this small. So a series that moved away from its sisters should drift back. This is the project's original idea, a gap to the peers that closes, on peers that really are nearly the same asset.
Search on 2026-12-31: practitioners describe single pair trades and one MIT thesis studies arbitrage between nearly identical preferreds (https://dspace.mit.edu/handle/1721.1/122455). I found no paper that tests a systematic book of
same-issuer gaps over the whole US market with quoted spreads.

## Data
WRDS TAQ daily table: best bid and offer at 13:00 and 16:00 and dollar volume for symbols with a preferred suffix, 2004 on. Dividends from Compustat daily security file. Issuer = the common part of the symbol.
Design 2004-2012 only. 2013-2024 is pulled only after the code is frozen; 2025 only after a pass.

## Signal and book
- Daily total return of each series from 16:00 mid to 16:00 mid. Residual = return minus the average of its sisters (at least one other tradable series of the issuer).
- Gap x = residuals added up with exponential forgetting; three speeds, 5, 20 and 60 days. Each is divided by the series' own residual volatility.
- Forecast of the residual return = ridge regression on the three gaps, refitted each January on all earlier days (first book year 2006).
- Signal uses quotes up to 16:00 on day t; the trade is done at 13:00 on day t+1 at the quoted bid or offer. Profit runs from 13:00 to 13:00. This leaves out bid-ask bounce by construction.
- Book: maximize forecast minus risk minus trading costs spread over the forecast's life, minus borrow (the same cost-aware solver as in the international idea). Issuer-neutral within a small tolerance because the forecast is a gap between sisters.
- Tradable: mid between $5 and $200, half-spread at most 50 bps at the signal, median dollar volume over 60 days at least $250k, at least 60 days of history.
- Costs: the quoted half-spread at 13:00 plus 1 bp. Borrow: 3% a year on shorts. Stress: twice the trading cost and 6% borrow.

## Bar
Design (2006-2012), at most 2 rounds: net Sharpe >= 1 (lower of daily and monthly), alpha t >= 2 (five factors, momentum, reversal, average preferred return; Newey-West), both halves > 0, stress > 0.
Then freeze, and one run on 2013-2024: the same, plus Lo-adjusted Sharpe >= 1 and Deflated Sharpe >= 0.95 counting 67 strategies. Then 2025 once: return > 0, Sharpe >= 0.5.

## Amendment 1, before any return was computed
The first look at symbols (one day, 2010-06-15) shows convertible and $1000-par preferreds next to the usual $25-par ones. They are not sisters of a $25 series. Tradable mid is therefore between $5 and $35, not $200.
The daily table has the NYSE suffix form only; Nasdaq preferreds carry five-letter symbols without a suffix and are left out.
Compustat gives reused letters a number ("BAC.PS.1"); the number is dropped, since each version covers its own dates.

## Amendment 2, before any return was computed
Dollar volume in the table is in dollars, so the floor is written as $250,000. Dividends now come from every Compustat issue with a preferred-style symbol, not only issue type "preferred", which had missed trust preferreds.
A series is tradable only if a dividend is on record in the last 100 trading days; without that its ex-dates would look like price gaps.

## Design round 1 (2006-2012): FAIL. Gross Sharpe 2.04, net -0.47, alpha t -0.84
The pull is real but the book traded 70% of capital a day. A look at the design years only: with fixed-coupon sisters the pull over the next 20 days has the right sign in every year but 2006, 20 to 140 bps per unit of gap against about 15 bps for a round trip;
the 5-day speed adds trades and little pull. The book also put up to twice its capital in one series.

## Design round 2, the last one. Rules fixed before running it
- Sisters must pay fixed coupons: the last two dividends on record differ by less than 2%. A floating-rate series is not the same spring as a fixed one.
- Speeds 20 and 60 days only. Target = residual return summed over the next 20 days. The force may only pull back (coefficients at most zero). Forecasts are halved, because in idea 21 the measured slope of outcome on forecast was about one half.
- Trading cost is spread over the forecast's life, measured at a lag of 20 days, at least 20 days.
- At most 15% of capital in one series, and at most its median daily dollar volume at $10 million of capital (20 days at 5% of volume). Risk aversion is one number, set so that design volatility is near 10%; it is frozen with the rest.
- Everything else as before.
- Two repairs to the bookkeeping, also before the run: a held series that stops qualifying (a wide quote for a day, a missing dividend) is no longer dumped at once; its forecast becomes zero and the solver decides when to sell.
  A series without any quote for 20 days is closed: at its last mid if that was at least $20 (called at par), otherwise long positions lose another 30%.

## Design round 2: FAIL. Net Sharpe 0.54 (monthly 0.68), alpha t 1.78, first half -1.6% a year. Idea 27 is dropped as written
The book was 65% net long on average and lost 14% in one day of 2008-2009. Its forecasts say nothing about the market or the issuer, yet it carried both, because their recent volatility was low before the crisis.

# Idea 28: sister springs, hedged. Rules fixed before running it (strategy 68 in the count)
This is a third look at the same design years, so it breaks the two-round limit I set above. I count it as a separate strategy, allow one design run only, and keep the same bar. 2013-2024 quotes of preferred shares have not been downloaded.
- One change: the volatility of the average preferred and of each issuer is multiplied by 3 in the risk model, so that the solver pairs sisters against each other instead of holding the market. Risk aversion is reset to give about 10% design volatility.
- Bar as before (design: net Sharpe >= 1 daily and monthly, alpha t >= 2, both halves > 0, stress > 0). If it misses, sisters are closed for good.

## Idea 28 design run: FAIL. Net Sharpe 0.37, alpha t 1.10, first half -0.9% a year. Sisters are closed
The pull between same-issuer preferreds is real before costs (gross Sharpe 1.0 to 2.0) and strongest in 2010-2012, but 2007-2009 lost money in all three versions. 2013-2024 quotes were never downloaded.
