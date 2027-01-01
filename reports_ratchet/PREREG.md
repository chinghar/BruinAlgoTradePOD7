# A Brownian ratchet: blank-check shares above their cash floor. Rules fixed before any return was computed (2026-12-31)

## Idea
The proposal's oscillator needs a restoring force. Pre-merger blank-check shares (SPACs) have a one-sided one: each share can be redeemed for its cash trust.
Below the trust value the spring is stiff and certain; above it there is none. A particle that diffuses above a rising wall, pushed back only from below, drifts up: a ratchet.
Buy where the spring acts (below the wall), keep upward kicks, leave when the wall is too far below to protect, never hold through the merger, when the wall disappears.

## Identification (point in time, no hindsight)
- CRSP name record in force has "ACQUISITION" or "ACQ" in the name, or SIC 6770, or NAICS 523910, 525990 or 561499; share codes 10, 11, 12; first listed 2003 or later.
- Cold from birth: over its first 20 trading days the median price is 0.88 to 1.06 of a unit price U in {6, 8, 10} and the daily volatility is below 1%.
- The spell ends at the first name record that no longer qualifies (the merger closed) or at delisting.

## Wall
- Listed 2010 or later: $10.00 at listing (only U = 10 accepted), growing at 79% of the T-bill rate (trust interest after 21% tax).
- Listed before 2010: 0.97 U (typical trusts held 95-99% of the unit price), growing at 65% of the T-bill rate. Actual trust values are not used; newer trusts of $10.10-10.25 are understated.

## Trading
- Prices are bid/ask midpoints, costs the quoted half-spread + 5 bps on every trade. Stress: double. Universe: 20-day median dollar volume >= $250k, listed 20 days.
- Enter at the next close when the midpoint is below the wall by more than the round-trip cost (static friction). Leave at the next close when it is more than 5% above the wall.
- Leave at the close 10 trading days before the spell ends by merger (closing dates are public weeks ahead through the proxy statement). Redemption at trust, which a real
  holder could choose, is not modelled. Liquidations are held to the payout. Other delistings: CRSP delisting return, -30% if missing.
- Equal weights, at most 5% each, long only, no leverage. Idle money earns T-bills. Returns are in excess of T-bills.

## Runs on the design years, 2005-2012 (2)
- NAIVE: every identified SPAC at any price, same exits before mergers (no spring). FULL: the ratchet.
- Stop bar: FULL net Sharpe >= 1.0, alpha t >= 2 (FF5 + Mom + ST_Rev, Newey-West 6), stress net return > 0, alpha over NAIVE + factors t >= 2.

## One run on 2013-2024, pass bar, all required
1. Net Sharpe >= 1.0 (Lo-adjusted for autocorrelation >= 1.0 as well, because quiet prices can flatter it). 2. Net alpha t >= 2. 3. Net return > 0 in 2013-2018,
in 2019-2024 and in stress. 4. Physics: alpha over NAIVE + factors t >= 2. Then 2025 (CRSP v2), one run: net return > 0 and net Sharpe >= 0.5.

## Honesty
Eleventh candidate of this session. That SPACs bought near trust did well in 2010-2020 is published (Gahng, Ritter, Zhang 2023), so the premium itself is not new and the choice of this
market is informed by that. New, as far as I know: the ratchet rule (one-sided spring, friction entry, escape exit) with walls inferred without trust data.
Returns will be small in absolute terms: this is a cash-plus strategy.

## Design round 1 (2005-2012): FAIL, net Sharpe -0.05, but the identification rule leaked
Looking at the worst holdings showed merged companies still coded as blank checks (Jamba, Boise, Heckmann, Millennium India, Navios Acquisition), held for months or years after their
mergers. That breaks this document's own rule "never hold through the merger".

## Amendment 1 (design round 2, the last one; data after 2012 not pulled)
- A spell also ends at the first change of company name, not only when the name record stops qualifying.
- Broken wall: a midpoint below 0.85 x wall means there is no trust behind the share any more. Leave at the next close and never re-enter. Applies to NAIVE and FULL.
Everything else, the stop bar and the test are unchanged. If the screen fails again the idea is dropped.

## Design round 2: FAIL. Dropped by the rule above, 2013-2024 not run and not pulled
FULL net Sharpe 0.17, alpha t 0.50, stress slightly positive, no gain over NAIVE. The sample is thin: 72 SPACs that ended, held mostly in 2007-2009, none held in 2010-2012,
with trust values that had to be guessed. Modern SPACs ($10 trusts, 2010 on) are therefore untested here, not refuted.

## Override of the stop rule (2026-12-31, before any SPAC data after 2012 was pulled)
The idea failed its design screen twice and this document says it is dropped. The user, told this and told that a pass is unlikely (about 1 in 3), asked for one run on 2013-2024.
Reason for the exception: the screen held almost only 2007-2009 SPACs with guessed trust values. Model code is unchanged since design round 2 (hash checked by the script), the pass bar is
unchanged, the run is locked to one use and is reported either way. A pass counts for less than it would have without the override. 2025 is not pulled.

## Result of the single 2013-2024 run: FAIL
FULL: net Sharpe 0.73 (needed 1.0), Lo-adjusted 0.43 (needed 1.0), alpha t 1.80 (needed 2), 2.6% a year over T-bills, volatility 3.6%, max drawdown 3.7%.
Passed: both halves positive (0.1% and 5.1% a year), stress positive (Sharpe 0.58), physics (alpha over NAIVE t 2.24; NAIVE net Sharpe 0.45, drawdown 17.5%).
About three quarters of the total profit came from 2020 alone (24.0 of 31.9 points). 2023 and 2024 lost 1.0% each. Almost nothing was held before 2018.
The idea is closed. 2025 was not pulled. No variation is to be tuned on 2013-2024.
