# A portfolio of tethers. Rules fixed before the sleeves were combined (2026-12-31)

## Idea
"Do gaps ring or fade?" asked of several things that are really tied to something: a fund to its assets, a takeover target to its offer, implied volatility to realized volatility.
Each gap fades, each is too noisy or too small alone, and the tethers have nothing to do with each other. The user has allowed the physics rule to bend; the metric, relation and
novelty rules stand.

## Sleeve rule (uses design years only)
From every idea of this project, one version per kind of tether, the one with the highest design net Sharpe. A sleeve is in if on its design years (a) net Sharpe >= 0.3, (b) it still makes
money in its own stress case, (c) it is not a long-only stock-market portfolio.
- In: closed-end funds FULL_M (design net Sharpe 1.63, stress 0.91); takeover traps FULL 0.03/0.05 (0.39, stress 0.19); index volatility CONST (0.96, stress 0.56).
- Out by (b): stock volatility gaps, index against stock straddles, auction kicks. Out by (a): Treasury springs, SPAC ratchet, corrected earnings springs. Out by (c): Gibbs portfolio.
All sleeve rules, coefficients and costs stay exactly as frozen in their own files.

## Combination
- Equal risk: each sleeve is scaled to the same volatility, measured on 2002-2012, then fixed. No optimization on past returns. Total scaled to 5% volatility on 2002-2012.
- Calendar months. A fund period (3rd trading day to 3rd trading day) belongs to the month it starts in; an option cycle belongs to the month it expires in.
  Because cycles straddle months, everything is also computed with option cycles moved one month earlier, and the lower Sharpe ratio counts.
- Alpha: FF5 + Mom + ST_Rev + last month's market return, monthly, Newey-West 6.
- Stress, all at once: funds 1.5x cost and 6% borrow, takeovers 2x cost, options the full quoted half-spread and 2x hedge cost.

## Steps
1. Design, 2002-2012, 1 run. Go on only if net Sharpe >= 1, alpha t >= 2, stress > 0.
2. One run on 2013-2024. Pass bar, all required: net Sharpe >= 1.0; alpha t >= 2; net return > 0 in 2013-2018 and in 2019-2024; net return > 0 in stress;
   Deflated Sharpe >= 0.95 counting 20 strategies tried. Reported: each sleeve, and the portfolio without the fund sleeve.
3. If 2 passes: one run on 2025, unseen for takeovers and options: net return > 0 and net Sharpe >= 0.5. Stock-based SPAC data for 2025 stay unpulled.

## Honesty
- The fund sleeve's 2013-2024 result is already known (net Sharpe 1.11, alpha t 4.21), and so is its weak 2025-2026 (0.25). It is in because of its design numbers, but the decision to build
  a portfolio was made knowing them. The takeover and option sleeves have never been run after 2012: the portfolio without funds is the clean part of the evidence.
- Selling index volatility is a known premium with crash risk. The fund discount and merger premia are known too. New, as far as I know: network springs with dry friction on funds,
  finding takeovers from a freeze relative to the product-network bath, and treating them as one book of fading gaps.

## Design result (2002-2012): continue
Net Sharpe 1.57 (1.68 with option cycles one month earlier), alpha t 4.36, stress Sharpe 0.76, without funds 0.95. Scales frozen in `frozen.json`. 2013-2024 not run yet.

## Result of the single 2013-2024 run: FAIL
Net Sharpe 0.52, alpha t 0.57, stress negative, Deflated Sharpe 0.46. The clean part (takeovers and options, never run after 2012) lost money: Sharpe -0.14.
Only the fund sleeve held up (1.10, alpha t 3.80), and that result was already known. Step 3 (2025) not run. Closed.
