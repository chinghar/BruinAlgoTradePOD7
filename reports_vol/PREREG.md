# Do peer volatility gaps ring or fade? Rules fixed before any option data was pulled (2026-12-31)

## Idea
Same oscillator as the proposal, moved from prices to implied volatility, which does have an anchor: the volatility the stock actually shows.
Displacement of firm i: x = log(30-day implied vol) - log(realized vol, 252 days). Forces: spring to zero, spring to the firm's own usual x
(trailing mean, up to 12 months, at least 6), springs to TNIC peers (row-normalized similarity, L x), inertia (last month's change in x).
Trade: delta-hedged one-month straddles, long where the net force on volatility is up, short where it is down.

## Data and trading
- OptionMetrics. Signal: close of the first trading day after the monthly expiry. Trade: quotes at the next day's close. Hold to the next expiry, no early exit.
- Straddle: strike nearest the stock price (within 5%), both legs with bid > 0, open interest > 0 and standard settlement; half-spread <= 12.5% of the premium.
- Common stocks (shrcd 10, 11), price >= $10, at least 200 days of returns. No option return after 2012 is loaded in the design stage.
- Hedged daily at the close with Black-Scholes delta at the entry implied vol; stock hedge costs 5 bps per dollar traded. Dividends included. Early exercise ignored.
- Option cost, main case: half of the quoted half-spread at entry (patient execution; Muravyev and Pearson 2020). Stress: the full quoted half-spread.
- $1 premium long, $1 premium short. Return = profit / capital, capital = long premium + 20% of the short straddles' stock value.

## Models and books (6 design runs, July 1998 - December 2012)
- RAW: spring to realized vol only (the known Goyal-Saretto 2009 sort). OWN: both own springs. FULL: all four forces.
- Coefficients: pooled OLS of the straddle's return on premium (clipped at -2 and +2 for the fit), minus peers' average, on the forces.
- Q0.2: equal weight, top minus bottom fifth. SLIP: static friction, a position opens only by the amount its force exceeds its own trading cost, capped at 5%.

## Stop bar (design)
Pick = FULL book with the higher net Sharpe. Drop the idea without a test run unless: net Sharpe >= 1.0, alpha t >= 2, net return > 0 in the stress case.

## One run on 2013-2024, pass bar, all required
1. Net Sharpe >= 1.0. 2. Net alpha t >= 2 on FF5 + Mom + ST_Rev + the average straddle return of the universe (Newey-West 6).
3. Net return > 0 in 2013-2018, in 2019-2024 and in the stress case. 4. Physics: alpha over RAW (same book) + factors, t >= 2.
Reported: shuffled networks, OWN. 2025 is held back.

## Honesty
Fifth candidate family of this session, first on option returns. Closest known work: Goyal-Saretto 2009 (own vol gap), Li-Yang 2025 (peer option momentum, analyst links).

## Outcome of candidate 5 (stock against stock): DROPPED at the design screen, no 2013-2024 run
FULL SLIP net Sharpe 0.54, alpha t 0.82, stress negative. Gross Sharpe 2.65; the peer spring is the strongest force (t 10.7). Spreads consume it.

# Candidate 6: collective mode against local modes (written before any index option was pulled)
In a network of coupled oscillators the collective (zero) mode and the local modes are separate degrees of freedom. The index straddle is the
collective mode; stock straddles carry the local ones. Short $1 premium of S&P 500 straddle, long $1 premium of stock straddles. Equal premium
means equal exposure to a proportional change of all volatilities, so the collective volatility shock cancels. No hedge ratio is fitted.
- Index leg: SPX, monthly, strike nearest spot, same signal and entry days. Settled at the Friday open (AM settlement), hedged daily to Thursday's close at 1 bp.
  Option cost: half (main) or all (stress) of the quoted half-spread at entry. Capital = long premium + 15% of index notional.
- Long leg, no short stock options: TOP = equal weight, top fifth of the forecast. SLIP = weight by forecast minus own trading cost, where positive, cap 5%.
- Forecast coefficients: those already fitted in the design above, unchanged. Models: DISP (all stocks equally, no physics), RAW, FULL. 5 design runs.
- Stop bar: the FULL book with the higher net Sharpe must have net Sharpe >= 1.0, alpha t >= 2, stress net return > 0, and alpha over DISP + factors t >= 2.
- Test on 2013-2024: pass bar as above, with DISP as the no-physics base in rule 4.
Known relatives: correlation risk premium and dispersion trading (Driessen, Maenhout, Vilkov 2009).

## Outcome of candidate 6: DROPPED at the design screen, no 2013-2024 run
FULL TOP net Sharpe 0.67, alpha t 0.74, stress negative. Option data after 2012 has not been pulled.

# Candidate 9: relaxation of the collective mode (written before any timing result was computed, 2026-12-31)
Known when writing: on 1998-2012 the hedged SPX straddle lost its buyer 9.6% of premium a cycle (sd 24%), so selling it blindly is already strong there. The repo also
tested CBOE volatility-premium indices before (E13), so the existence of a premium after 2012 is not news. The timing rule and SPX option quotes after 2012 are unseen.
- Oscillators: the 500 largest common stocks at each signal day. u5, u21, u252 = log realized volatility over 5, 21, 252 days.
  Displacement x = u21 - u252, velocity v = u5 - u21. Next cycle's log realized volatility minus u21 =
  c0 - k x + a v - kappa (x - peers' x) - eta (v - peers' v): own spring, inertia, springs and dashpots to TNIC neighbours.
- The constants are fitted once by pooled OLS on the stock panel, 1998-2012. They are never fitted on the index or on option returns.
- The index is the collective oscillator. The same equation with the same constants gives its expected volatility; its neighbours are the 500 stocks (cap-weighted means).
- Force = log(straddle's implied vol) - expected log volatility. Volatility data end the day before the trade; the implied vol is the quote being traded.
- Linear response with static friction: premium sold is proportional to max(force - cost, 0), at most twice its design-years average. Never long volatility.
- Capital: 4% of capital in premium sold at the average position (about one dollar of index per dollar of capital). Costs as in candidate 6 (half the quoted half-spread;
  stress: all of it, and double hedge cost).
- Design runs, 1998-07 to 2012 (3): CONST = always sell the same premium (no physics). OWN = own spring and inertia only. FULL = with the network.
- Stop bar: FULL net Sharpe >= 1.0, alpha t >= 2, stress > 0, alpha over CONST + factors t >= 2.
- One run on 2013-2024, pass bar: net Sharpe >= 1.0; alpha t >= 2 (FF5 + Mom + ST_Rev + average large-stock return); both halves and stress > 0;
  physics: alpha over CONST + factors t >= 2.

## Outcome of candidate 9: DROPPED at the design screen, no 2013-2024 run
FULL net Sharpe 0.53, CONST 0.96. The stock network forecasts index volatility without bias, but timing by the force lowers the Sharpe ratio.
