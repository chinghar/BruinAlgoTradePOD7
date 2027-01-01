# Creep of dividend futures (idea 33): rules

Written on 2027-01-01, before any European futures price after 2012-12-31 was read.

**Law.** A dividend future is a viscoelastic solid under the load of the stock index. A push (index return) bends it at once, and it goes on creeping the same way while the stored push relaxes: w(t) = sum over l of exp(-l/5) x(t-l), x = return of the front Euro Stoxx 50 future, l in trading days, 20 terms. The next day's return of the dividend future, less its usual share of the index return, has the sign of w.

**Link to the original idea.** The proposal asked whether gaps between coupled assets ring or fade. This is the overdamped limit of one coupled pair: index and dividend strip.

**Data.** OptionMetrics Europe: Euro Stoxx 50 dividend futures (security 712879), index future (504880), closing prices. Design: to 2012. Test: 2013 to 2020, one run. Held back: 2021 to the end of the data (February 2023), one run, only after a pass.

**Trade.** Contracts that expire two, three and four calendar years after the current year, equal weights. Position = w / its standard deviation over 250 days, cut at 1 in size, changed only when off by more than 0.5. Hedge: index future, slope over the past 250 days. Signal and trade at the same close. Nothing is refitted.

**Costs.** 15 basis points of the dividend future for each unit traded, a tenth of that for the index leg, and a full roll once a year. Doubled: 30.

**Rivals.** TREND: the same book on the strip's own return of the last five days. LAST: on the last index return only.

**Bar, 2013-2020.** Net Sharpe at least 1, plain and adjusted for autocorrelation. Alpha t at least 2 against index and Bund futures (Newey-West). Net return above 0 in 2013-2016 and in 2017-2020. Above 0 at doubled costs. Net Sharpe above both rivals. Deflated Sharpe at least 0.95 with 1,570 trials. Entered one close later: net Sharpe at least 0.5.
**Held back.** Net return above 0 and net Sharpe at least 0.5.

**Claims about the law, 2013-2020.** (1) The push forecasts the next day's hedged return, t at least 2, with the strip's own hedged trend in the same regression. (2) The same when a day is skipped. (3) The effect is there in each of the years two, three and four of the strip, t at least 2.

**Design result (2009-03 to 2012).** Net Sharpe 1.93 at 15 basis points, 1.09 at 30, 1.10 one close later. TREND 1.85. Deflated Sharpe 0.80 on this short window. Relaxation times of 2 to 8 days and bands were looked at; 5 days was taken as the middle of a flat region.

**Known weak spots.** The market is small: about 5,000 contracts a day in these years, each worth about 10,000 euros. The quoted spread is not in the data; 15 basis points is an assumption. The creep was weaker in 2010-2012 than before.

If the test fails, there is no second version on these years.
