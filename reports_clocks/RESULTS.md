# Two clocks: results

**Verdict: a real effect, too small to trade. Dropped on 2012 and earlier data; 2013 and later were never read for it.**

Inside a day a stock has a share clock (share of the day's shares traded so far) and a trade clock (share of the day's trades so far). D is the mean absolute step between them. The idea: moves made while the clocks run apart last, moves made in step come back.

- As a law it is very sure. On 1,015 to 1,287 days of 2005-2012: common move times D t 9, own move times D t 7 to 8.
- As a trade it is weak. The edge is 4 to 9 basis points per trade at the extremes. Net Sharpe of the book at $10 million: 2.7 in 2005, 1.8 in 2006, 1.2 in 2007 and 0.57 in 2012. In 2012 the plain version without the clocks made 0.74.
- Closest known measure: the average-price bias (APB) from Chinese broker research ([summary](https://zhuanlan.zhihu.com/p/116785322)).

No rules were frozen and no test was run. Code: `src/netspec/edge/clocks.py`, `scripts/clocks/run.py`. The numbers above come from design runs noted in the project log; their printouts were not kept.

The code names a `PREREG.md` in this folder. It was never written, because the idea was dropped before that step.
