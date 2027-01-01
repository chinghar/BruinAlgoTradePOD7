# Newton's law of cooling on the fear curve. Rules fixed before any of these returns was computed (2026-12-31)

Twenty-fifth idea. The user requires that it passes the project's metrics and is novel as far as I know.

## Idea
Fear is a temperature. After a shock it cools toward the room: the average level of the past year. The curve of forward volatilities is the market's own statement of how fast it will cool. Newton's law, fitted on past cooling only, gives another.
The gap between the priced and the physical cooling path is what a holder of volatility futures loses or earns. Volatility funds trade for a few basis points while moving 4% a day, so costs, which killed most earlier ideas, hardly matter.
Known already: volatility futures lose money in calm markets, and the slope of the curve predicts their returns (Simon and Campasano 2014; Johnson 2017; Cheng 2019). New, as far as I know: the mispricing measured against a fitted cooling law at
two points of the curve, and the book that holds both ends against each other.

## Data
- Temperature: at-the-money implied volatility of S&P 500 options at 30 to 365 days (OptionMetrics volatility surface).
- Design 1998-2012 on synthetic funds: the daily return of rolling 30-day (front) and 150-day (middle) forward 30-day volatility, built from the same surface. They are compared with the real fund VXX in 2009-2012; the design is void unless weekly returns
  correlate at least 0.8.
- Test 2013-2024 on real funds: VIXY (front), VIXM (middle), SPY, CRSP returns. 2025 held back. No volatility fund return after 2012 was read in this project.

## Model
x = log 30-day implied volatility, m = its mean over the past 250 days. Cooling: E[x(t+T)] = m + (x - m) exp(-k T), k from a regression of 21-day changes, refitted each January on earlier data. Mispricing of end i:
p = log forward volatility at T_i minus the expected x at T_i, per month to run. Second force: velocity v, the change of x over 5 days (inertia). Outcome: return of the fund over the next 5 days, starting one day after the signal, per unit of its volatility.
Pooled regression through the origin on p and v, each per unit of volatility, refitted each January, first forecasts 2000.
Book: minimum-variance step on front, middle and SPY with the 120-day covariance (30% shrunk to its diagonal), zero expected return for SPY (a pure hedge), front position at most 30% of capital, daily, moved only halfway to the target each day.
Signal at a close, trade at the next close. Costs: 5 bps a side for the volatility funds, 1 bp for SPY; short positions in volatility funds pay 4% a year. Expense ratio 0.85% a year is charged to synthetic returns. Reported at 10% yearly volatility.
Comparisons: CONST, a constant risk-scaled short of the front end with the same hedge; SLOPE, the same model with the slope of the curve in place of p and v.

## Bar
Design 2000-2012: net Sharpe >= 1 (daily and monthly), alpha t >= 2 (five factors, momentum, reversal, SPY, and the CONST book as the asset class; Newey-West), net return > 0 in 2000-2006 and 2007-2012, and with costs doubled. At most two rounds.
Test 2013-2024, one run: the same with halves 2013-2018 and 2019-2024, and Deflated Sharpe >= 0.95 counting 64 strategies. Then 2025 once: return > 0, Sharpe >= 0.5.

## Design round 1 (February 2000 - 2012): bar met, with two reservations
FULL: net Sharpe 1.33 daily, 1.26 monthly, alpha t 4.01, both halves positive, doubled costs 1.16, correlation -0.04 with the constant short, positive skew. SLOPE, the known signal: 1.74, 1.43, alpha t 5.23. CONST: -0.10.
- The synthetic front fund matches VXX (weekly correlation 0.945, 2009-2012), the middle one VXZ (0.887). With the real VXX and VXZ from TAQ quotes in August 2009 - 2012: FULL 0.91, SLOPE 1.35, CONST 1.11. One or two more days of delay change little (0.92, 0.74; 1.38, 1.42).
- The cooling law as imposed does worse than the plain slope. The restriction that the mispricing is the slope minus the whole physical cooling is too strong.
A test of mine first failed because it expected the wrong sign in a toy example; the check for use of later data passed throughout.

## Round 2, the last (written before it was run)
FULL becomes the unrestricted version with three forces per month to run: slope s (priced), cooling c = expected physical change of x under Newton's law, and velocity v. The regression decides how much of the cooling the market has priced. Round 1 is the case where the
weights of s and c are equal and opposite, SLOPE the case where c and v have none. Nothing else changes. The bar is the same and applies to the synthetic funds; real funds 2009-2012 are reported.
If the bar is met, this version is frozen for the test whatever its rank against SLOPE, and SLOPE is reported beside it.

## Round 2 result (February 2000 - 2012): bar met
FULL: net Sharpe 1.41 daily, 1.22 monthly, alpha t 4.19, both halves positive, doubled costs 1.23; with the real VXX and VXZ in 2009-2012 1.25, one day later 1.22. SLOPE: 1.74, 1.43, t 5.23, real funds 1.35.
Last coefficients (2012): slope -0.29, cooling +0.04, velocity -0.07. The physical cooling adds little; most of the signal is the known slope effect.

## Frozen for the test (written before any fund return, volatility surface or result after 2012 was read)
- One run of FULL (slope, cooling, velocity) on January 2013 - December 2024. Funds VIXY, VIXM, SPY with CRSP returns. Until December 2012 the regressions, volatilities and covariances use the synthetic funds, afterwards the real ones. Refit each January. Everything else as in round 2:
  signal at a close, trade at the next close, half the way to the target each day, front position at most 30%, 5 bps a side, 4% a year for shorts in volatility funds, 1 bp and 0.5% for SPY.
- Data check before the run counts: weekly correlation of real and synthetic funds at least 0.8 (front) and 0.7 (middle), at most 1% missing days.
- Pass needs all of: the lower of daily and monthly net Sharpe >= 1; alpha t >= 2 on five factors, momentum, reversal, SPY and the CONST book; 2013-2018 and 2019-2024 positive; doubled costs and borrow positive; Deflated Sharpe >= 0.95 on monthly returns counting 64 strategies.
- Reported beside it: SLOPE, CONST, one day later. If it passes: 2025 once, return > 0 and Sharpe >= 0.5, for as much of 2025 as the option data cover.
Frozen code: cooling.py 5856775be2589ee5, run.py 7c976c709d040ef3.

## Test result (2013-2024, one run, frozen code): FAIL. Closed
FULL: net Sharpe 0.11 daily, 0.10 monthly (needed 1), alpha t 0.39, doubled costs -0.18, Deflated Sharpe 0.02. SLOPE 0.32, CONST -0.02. Data checks passed (weekly correlation of real and synthetic funds 0.94 and 0.87). 2025 was not run.
Costs were also set too low for VIXM: its median quoted spread was 19 bps, 9.5 a side, against the 5 assumed. The slope of the curve has lost most of its power since 2013, the cooling law added nothing.
