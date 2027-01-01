# Closing-auction kicks, version 2. Rules (2026-12-31)

Version 1 (`PREREG.md`) failed its screen on 2013-2024: net Sharpe 1.22 daily, 0.79 monthly, 0.74 Lo-adjusted. Every year made money, but the book let its risk grow in a crisis (March 2020 alone +24.6%), and that month broke the monthly Sharpe. See `RESULTS.md`.

**This is a second look at the US common stocks of 2013-2024.** I chose the first change below after seeing why version 1 failed. So a pass on those stocks is weaker evidence than a first pass. Two things keep it honest: a group of securities never used before, and the held-back years 2025-2026, which nobody has read for this idea.

## What is new. All of it chosen on 2004-2012 only
1. Temperature. Risk aversion is multiplied by the temperature of the auction: the mean square kick of the past five days, in units of each stock's own variance, over its median of the past 250 days, never below 1. Hot auctions, smaller positions. Design years: daily net Sharpe 1.98 to 2.42, worst drawdown 3.1% to 1.4%. Six versions were tried and all helped.
2. One-week gap. The gap to peers built up over the past five days joins the forecast. Design years: 2.42 to 2.64. The four-week gap of the original proposal was tried as well; its coefficient is about zero. Own past returns (not against peers) made the book worse and the day's order flow added nothing; both are left out.
3. Second group, "others": every other security with a closing auction in the files and the same volume, price and spread limits: exchange-traded funds, depositary shares, companies incorporated abroad, property trusts. About 330 a day in 2010-2012. Nothing is fitted on them: they are traded with the coefficients of the common stocks. Their auction prices after 2012 have not been downloaded at the time of writing.

Everything else is as in version 1: forecast, filter, ladder, the rule that orders only lean against the kick, limits, costs, hedge. Beta for the hedge may now lie between -4 and 4 (inverse funds).

## Book
Main: both groups together on $50 million ("both FULL"). Also shown: each group alone, doubled costs, own kick only (PLAIN), $10 million and $250 million.

## Design result, 2006-2012, ten seconds of random news
Both groups: net Sharpe 2.77 daily, 2.32 monthly, 1.69 Lo-adjusted; doubled costs 1.40, 1.32, 1.38; PLAIN 1.51, 1.63, 1.23. Others alone 1.50, 1.33, 0.94. Weak spot: 2007 loses money (net Sharpe -0.9).

## Bar. The Deflated Sharpe counts 120 strategies (70 earlier ideas, 50 versions of this one)
Two runs on 2013-2024, each once, behind a lock. Both must pass every line. First the screen with ten seconds of random news; if it fails, stop. Then the test with the real quotes of 15:59:50 on every day.
- Both groups, $50 million: net Sharpe >= 1 (lowest of daily, monthly, Lo-adjusted); alpha t >= 2 (five factors, momentum, short-term reversal; Newey-West); both halves positive (border: end of 2018); doubled costs above 0; above PLAIN; Deflated Sharpe >= 0.95.
- Others alone (first look): net Sharpe >= 0.5 and alpha t >= 2.
Held back, January 2025 to December 2026, one run after a pass: both groups, return > 0 and net Sharpe >= 0.5.
No third version of this idea on 2013-2024.
