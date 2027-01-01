# Everything we ever registered: a portfolio without survivor bias. Rules fixed before any unread later year was run (2026-12-31)

Twenty-sixth idea. The user requires that it passes the project's metrics and is novel as far as I know.

## Idea
Twenty-five ideas were registered in this search, screened on early years and mostly dropped. Each looks for a different small force: contracts that pull prices together, scheduled flows, cooling volatility, peer gaps. Alone none survived its test. If their profits
are real but small, and unrelated, a book holding all of them should be steadier than any of them. Usual portfolios of strategies are built from survivors, which overstates them. This one is built from the registry, failures included, by a rule that never looks at later years.

## Entry rule, mechanical
Every idea of this search whose registered main book had a positive net Sharpe in its last early-years (design) run and is market-neutral by construction. One book per idea: the version carried to a later test, or else FULL of the last design round.
Read before (later years known to me one by one): closed-end funds (design 1.62), takeovers (0.71), short index straddles (0.82), SPACs (0.17), crypto carry PLAIN (2.22), scheduled flows (1.61), cooling volatility (1.41).
Unread (FRESH, later years never run): last half hour (1.02), two-witness stock selection (1.05), peer gaps in 21 markets (0.86), stock volatility gaps (0.54), index against stock straddles (0.67), index straddles timed by the stock network (0.53),
auction string in Treasury bonds (0.45), coin peer gaps (0.17), coin pressure (0.63), coin network modes (0.34).
Left out by the rule: Treasury curve springs (-0.11), twin shares (-0.19), fund peer gaps (-1.06), midday gaps (-0.05), US earnings heat and oscillator (negative once their split leak was fixed). Left out as not market-neutral: the Gibbs portfolio, long-only stocks.

## Book
Monthly. Each sleeve's net return is divided by its own design-period volatility, a number fixed before the test. All sleeves that are live get the same weight; the sum is divided by the square root of their number and scaled to 10% volatility on that assumption.
Crypto sleeves are live only from January 2023, after their own design years; all others from January 2013. Nothing is re-weighted, dropped or re-fitted beyond each sleeve's own frozen rules. Parameters fitted in the design stay as frozen there.
Net of each sleeve's own costs. Stress: each sleeve's own registered stress case.

## Bar, one run on 2013-2024, all required
1. Net Sharpe >= 1, and >= 1 after the correction for autocorrelation (Lo).
2. Alpha t >= 2 on five factors, momentum, reversal, last month's market, Treasury fund returns (IEF, TLT) and Bitcoin; Newey-West 6.
3. Net return > 0 in 2013-2018, in 2019-2024 and in the stress case. 4. Deflated Sharpe >= 0.95 counting 66 strategies.
5. Held-back check: the FRESH sleeves alone, same rule, 2013-2024: net return > 0 and Sharpe >= 0.5, the project's rule for held-back data.
If it passes: 2025 once with every sleeve whose data reach it, return > 0 and Sharpe >= 0.5.

## Honesty
- I know the later results of the seven read sleeves (net Sharpe 1.10, -0.10, -0.13, 0.73, 0.78 for 2023-2024, 0.54, 0.11), so conditions 1 to 4 are not a blind test. I expect them to come out near or above the bar. Condition 5 is the blind part.
- The portfolio of contract-bound gaps had to reach Sharpe 1 on its clean part. Here the clean part must reach 0.5, the lower rule for held-back data, but over twelve years and ten sleeves. This choice is made before seeing it and is disclosed.
- Seventeen books with thousands of stocks, bonds, options and coins are a research portfolio. Capacity is limited by the closed-end funds.

## Freeze (2026-12-31, before any unread later year was computed)
- Runner scripts/all/run.py sha256 97cd0e8b0ab9f32a. All 17 sleeves were first rebuilt on their own early years by this runner. Each matched its registered Sharpe
  (monthly sums where the original report used weeks or days: crypto carry 1.36, flows 2.17, cooling 1.22, last half hour 0.82, coin gaps 0.13, coin pressure 0.57, coin modes 0.48).
- Correction to the text above: the design numbers of carry, flows, cooling and last half hour quoted under "Entry rule" are weekly or daily Sharpes. The entry rule only needs their sign, which is unchanged.
- Later-year sleeves are stored without printing any return. The combined run happens once, behind a lock file. Idea 22 has its own frozen test, run separately; its result cannot change this portfolio.
- Amendment before the run: the data check counted months with a nonzero return and would have stopped on blank-check funds (43 months without a position) and crypto carry (3), which hold cash in those months by rule.
  It now counts stored months. No return was looked at. Runner sha256 5ec75bd673588442.

## Outcome on 2013-2024, one run: FAIL
Portfolio net Sharpe -0.16, alpha t -1.62, stress -1.77. The ten sleeves whose later years had never been read lost money together: -1.16. The seven read before had 0.96 together, alpha t 1.71.
The low mean correlation (0.004) did what it should, but there was no average profit to steady. Ideas that failed their early-years screen went on failing, above all those built on stock options and coins. Closed.
