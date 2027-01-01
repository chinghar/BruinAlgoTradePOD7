# Does the closing bell ring? A kicked oscillator on the peer network. Rules (2026-12-31)

Thirty-first idea (strategy 71 in the count for the Deflated Sharpe). It must be physics-based, pass the project's metrics with price impact charged from the first screen on, be related to the original proposal, and be novel as far as I know.

## Why this one
The proposal asked whether gaps between a stock and its peers ring or fade, and used four-week return gaps. Those gaps are mostly news, so most of the "displacement" is not a displacement at all and nothing pulls it back.
The closing auction gives a clean one. Index funds and other buyers who must trade at the close push the auction price away from the quotes that stood a moment before. That push is a kick at a known time, of a size we can measure:
kick = official closing price / last midquote before 16:00 - 1. The same damped oscillator on the peer graph then makes sharp predictions: how much of the kick is left a day later, whether it overshoots (rings), and whether the pull is stronger for a stock against its peers than for all stocks together.

## Known and new
Known: closing prices deviate from the last quotes and this reverses overnight (Bogousslavsky and Muravyev, "Who trades at the close?"). Impact of auction orders: Goyal, Jegadeesh and Wu (2025).
Not found in a first search, to be checked again before any claim: a peer-network oscillator fitted to auction kicks, and a costed strategy built on it that trades only in the closing auction.

## Exploratory looks already taken, all on 2004-2012 (design years)
Average reversal by size of kick and by year; a rough costed book (net Sharpe 2.1 to 2.5 at $50 million in 2006-2012); daily regressions: own kick against peers -0.90 (t -25), common kick -0.85, yesterday's kick 0.00, afternoon gap to peers -0.04 (t -7.5), morning gap -0.007 (t -2.6).
Raw TAQ check on four days: the "4 pm" quote of the WRDS table is the last quote before 16:00:00 and the CRSP close is the auction print.

## Model
A kick is a push on an overdamped spring. In design years 34% of it is gone by the first quote of the next day, 92% by 13:00 and all of it by the next close; it does not swing past zero, and yesterday's kick says nothing more. Forecast of the next close-to-close return against the average stock:
m = -(a k_elastic + b k_beyond + c gap(afternoon) + d gap(morning) + e gap(overnight) + f kick(yesterday)).
- k_elastic is the kick up to the elastic limit of 0.3 daily standard deviations, k_beyond the rest. A spring pulled past its limit does not come all the way back.
- gap(x) = x - mean of x over the 10 most correlated stocks (market-adjusted daily returns of the past 250 days, rebuilt monthly): the graph Laplacian applied to x.
- Wiener filter. The kick is measured from the quotes of 15:59:50, so it also holds ten seconds of news. Each stock's kick is multiplied by v / (v + n), where v is the mean square of its own past 60 kicks measured at 16:00 and n the variance of a ten-second move (0.0229 daily standard deviations, measured in 2010-2012).
One pooled regression, each stock weighted by 1/variance, refitted every January on all earlier days from 2004. Nothing else is fitted.

## Trade
Once a day, only in the closing auction of the stock's main exchange. At 15:59:50 a ladder of limit orders goes in for each stock. The amount bought or sold depends on the stock's own auction price and on things known at 15:59:50, never on another stock's auction price. Orders only lean against the kick: buy below the 15:59:50 midquote, sell above it. Position q maximizes
m q - cost of trading from today's holding to q - half the cost of trading q back to zero - (risk/2) variance q^2, with risk 40 on the book's capital. After the auction the market exposure of the book is hedged with SPY.
Universe: US common stocks, price at least $5, average dollar volume of the past 21 days at least $25 million, quoted spread at 15:59:50 at most 50 bps, and an auction print that day (from 2010; before that the file does not mark most NYSE prints). Half days: no trading. A trade is at most 1% of average daily volume and 10% of the usual size of the closing auction; a position at most 3% of capital.

## Costs, charged on every trade
Central: 1 bp fee per side; a quarter of a cent per share; impact in percent (a + b x yearly volatility) x root of (trade / average daily volume), with a, b = 0.16, 0.99 (NYSE large), 0.20, 1.29 (NYSE small), 0.67, 0.99 (Nasdaq large), 0.82, 1.21 (Nasdaq small), from Goyal, Jegadeesh and Wu; 0.5% a year on longs and on shorts; half a bp per dollar of SPY traded. Doubled costs: all of it times two.
Main book: $50 million. Also shown: $10 million and $250 million. The book runs at about 2 to 3% volatility of its capital; it is a small, steady book, not a 10% one.

## Comparison
PLAIN: own kick only (elastic part, part beyond the limit, same filter, same trading rule, same costs). The network and memory terms add something if FULL has the higher net Sharpe.

## Design rounds (all on 2004-2012)
1. First book, orders priced off the 16:00 quote: net Sharpe 2.06 daily, 1.75 monthly. 2. The same with an auction print required and delisting returns: 2.18 and 1.79.
Between rounds: networks (5, 10, 20 peers and the text-based network gave 1.7 to 2.1; random peers 1.3 to 1.4; no network 1.3). Order time: priced off the 15:50 quote the trade loses money, so the ladder needs quotes from the last seconds; 15:59:50 works, which is when the last order types on both exchanges still go in.
3. Orders priced off 15:59:50, elastic limit, Wiener filter, trades that only lean against the kick, higher impact for small Nasdaq stocks, a stock filter without hindsight. Tried on the way: exit after one day (0.57 at doubled costs), exit cost counted fully, half or not at all, risk 20, 40, 60 and 80, with and without filter. Chosen: half, 40, with filter.
Result of round 3, FULL at $50 million. 2006-2012 with ten seconds of random news: net Sharpe 2.08 daily, 1.95 monthly, 1.61 Lo-adjusted; 0.96 to 1.10 at doubled costs; PLAIN 1.02. 2010-2012 with the real quotes of 15:59:50 on all 749 days: 3.40, 2.87, 2.61; 1.75, 1.52, 1.21 at doubled costs; PLAIN 2.30. Every item of the bar passes.
Weak spot: 2007 earns almost nothing (net Sharpe about 0.3).
Order types: limit orders resting in the book of the main exchange take part in its closing auction, and auction-only offsetting orders can go in until the auction. A plain resting order can also be hit before the auction. On 60 sampled days of 2010-2012 that would cost about 2 bp per dollar traded out of a net edge of 7.8. The tests below assume auction fills; the cost of early fills will be measured again on sampled test days and reported.

## Bar
Deflated Sharpe counts 100 strategies: 70 from earlier ideas and 30 versions of this one.
Test, 2013-2024. Two runs, and both must pass everything:
- Screen: ten seconds of news are drawn at random from the moves measured in 2010-2012 (the quotes of 15:59:50 take about two hours to download). If this fails, stop.
- Test proper: real quotes of 15:59:50 on every day.
Pass: net Sharpe of FULL at $50 million >= 1 (lowest of daily, monthly and Lo-adjusted), alpha t >= 2 (five factors, momentum, short-term reversal; Newey-West), both halves positive (border: end of 2018), net Sharpe > 0 at doubled costs, FULL above PLAIN, Deflated Sharpe >= 0.95. US returns of these years were used by earlier ideas; auction kicks were not.
Held back, January 2025 to December 2026, one run after a pass: return > 0 and net Sharpe >= 0.5.
No change to the rule, the costs or the universe after this line is frozen.
