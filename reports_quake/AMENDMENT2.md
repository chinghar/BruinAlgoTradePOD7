# Amendment to version 2: wrong stock prices in Europe (written 2027-01-01, 10:34, before any corrected result was computed)

The one test run of version 2 (`test2.log`) is not clean. Looking for the reason of an 111% year in 2017, I traced 90 points of it to one Austrian stock. OptionMetrics Europe lists its price on several venues, and one venue mixes two listings: 36 euros and 945 Czech crowns for the same share, sometimes on consecutive days. My rule took each stock's closes from the venue with the most trading, and for this stock in 2017 that was the mixed one. The false daily moves of 2,500% made straddles pay 13 times their price. This is an error of mine, not a profit.

A check of all large moves (no option return was read) found more of the kind: share splits and spin-offs that OptionMetrics Europe shows as falls of 50% to 90%, with the adjustment factor unchanged. Each one pays a straddle that in truth was adjusted by the exchange.

## The repair, for every European stock and year
1. Stock prices come from Compustat Global (`g_secd`), which adjusts for splits, spin-offs and dividends, instead of OptionMetrics Europe. Price move = change of price over adjustment factor; total return = the same times the return factor. Names are matched by ISIN; names without a match by price: the one European share in Compustat whose closes equal the stock price stored with the options within 0.3% on at least 60% of sampled month days, at least three. Names still without a match are left out.
2. As before, where price move and total return differ by more than 10% (a distribution for which the exchange adjusts the contract), the total return is used.
3. The stock price stored with the day's option quotes must lie within 3% of that day's close, after the usual ratio of the two over the ten days before. Otherwise the quotes are not closing quotes and the stock is skipped that day.
4. Nothing else changes: same law, constants (from the United States only), trade, costs and bar. The US securities use CRSP and are not touched.

Both results will be reported, the run with the error and the repaired one. The repaired one decides. Because the repair was made after the first look, the result is less clean than the plan promised, and the paper must say so.

## The held-back run, fixed before it was made (2027-01-01)
`PREREG2.md` promised one run on expiries January to August 2025, all US securities. In detail: US common stocks and US others in one book, each forecast taken against the average of its own group on that day as in the test, constants from US common stocks of 2017-2024, same costs and sizes. Pass: return above 0 and net Sharpe at least 0.5. Each group alone is printed for information.

Slip in that run: the first printout (`held2_first.log`) also scored the expiry of 19 September 2025, outside the registered months. It was a winning month (+2.0%). The cut-off was corrected and the eight registered expiries are scored in `held2.log`. Nothing else changed.

## Second repair (2027-01-01, after the first repaired run)
Before writing the paper I compared the path of every European stock with the stock price stored with the options. 98.8% of the paths ended within 3% of it. One share did not: its ISIN belongs to several lines in Compustat, and the match had taken a line in Swiss francs that showed 36.93 every day while the stock moved. Sold straddles on it looked like sure gains: 17 of the 147 gross points of Europe.
Rule, for every name: the match by ISIN gives only the company. Of all its lines in Compustat the one is used whose closes equal the stock price stored with the options (within 0.3%) on the largest share of sampled days, at least 60% of them and at least three. A name without such a line goes to the search by price, as the names without an ISIN match do, and is left out if that fails too.
The run before this repair (net Sharpe 2.54) is kept as `repaired2_first.log`. The run after it decides and is `repaired2.log`. No other rule was changed.
