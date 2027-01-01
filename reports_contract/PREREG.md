# Contract-bound gaps: one book of springs that somebody is obliged to honour. Rules fixed before the sleeves were combined (2026-12-31)

## Idea
A gap fades for one of two reasons: habit (peers usually move together) or obligation (a contract or a law pulls the price to a known value). Seventeen screens in this project suggest that only the second kind
survives costs. Three independent obligations, each traded against dry friction:
- closed-end fund to the assets it owns (`reports_cef`, FULL_M: own spring plus peer network, friction step);
- SPAC to its cash trust, through the right to redeem (`reports_ratchet`, FULL);
- perpetual future to spot, through the funding payment (`reports_perp`, PLAIN with the stick-slip rule; the network version was no better, so the simpler one is used).
All rules, coefficients, costs and stress cases stay as frozen in those files.

## Book
One third of capital in each sleeve, always. No scaling, no optimization. A sleeve with nothing to do sits in T-bills. Monthly returns above T-bills; a crypto week belongs to the month it starts in.

## What is already known, and what is not
- Known before this was written: funds 2013-2024 (net Sharpe 1.11) and 2025-2026 (0.25); SPACs 2013-2024 (0.73); crypto carry 2020-2022 (2.2, robust 0.96). Two of three sleeves were therefore picked as known
  winners, and a good portfolio result on 2013-2022 proves little.
- Never read: crypto 2023-2026, SPACs 2025. This is the CLEAN part, and it has its own rule below.

## Steps, all conditions required
1. One run on 2013-2024: net Sharpe >= 1, Lo-adjusted Sharpe >= 1; alpha t >= 2 on FF5 + Mom + ST_Rev + Bitcoin + last month's market, Newey-West 6; return > 0 in 2013-2018 and 2019-2024; stress return > 0;
   Deflated Sharpe >= 0.95 counting 50 strategies. CLEAN: crypto sleeve alone 2023-2024, net Sharpe >= 1, Lo-adjusted >= 1, stress return > 0.
2. If 1 passes, one run on 2025: portfolio return > 0 and Sharpe >= 0.5; CLEAN: crypto 2023-2025 and SPACs 2025 together, equal capital, net Sharpe >= 1.
No second try with other weights or sleeves: that would be fitting on known results. Eighteenth candidate of this search.

## Limits already known
Funds hold about $1.5M. The exchange behind the crypto sleeve is closed to the user's location, so that sleeve needs another venue, whose funding was not tested. Exchange failure is not in the returns.

## Result of the single run on 2013-2024: FAIL. 2025 not run
Portfolio: net Sharpe 1.40, alpha t 2.67, 2013-2018 +0.7% and 2019-2024 +5.5% a year, stress Sharpe 0.86, Deflated Sharpe above 0.99. Failed: Lo-adjusted Sharpe 0.70 (needed 1), and the CLEAN rule: crypto 2023-2024
net Sharpe 0.78, Lo-adjusted 0.80, stress -0.04. 25.6 of about 37 points of profit came in 2020 and 2021. Funds and SPACs without crypto: 1.33, Lo-adjusted 0.91 (both known beforehand).
The alpha of the 24 crypto months is not meaningful (11 regressors). Closed: no other weights or sleeves will be tried on these years. Crypto 2023-2024 is now used; 2025-2026 is not.

## Override (2026-12-31, before any SPAC or crypto result of 2025 was read)
The portfolio failed step 1, so step 2 should not be run. The user, told this, asked for the 2025 check once. It is reported either way and cannot turn the FAIL into a PASS. A good result makes this a lead to
follow with paper trades; a bad one closes it. Conditions as written in step 2: portfolio return > 0 and Sharpe >= 0.5; CLEAN (crypto 2023-2025 and SPACs 2025, equal capital) net Sharpe >= 1.
- The fund sleeve of 2025 has been seen (about +1.2%). Crypto 2023-2024 has been seen. New are crypto 2025 and SPACs 2025. Crypto 2026 stays unread.
- The old CRSP daily file ends in 2024, so SPACs come from CRSP's new format (listings from 2019 on). It is first checked against the old file on 2023-2024. No rule changes.

## Result of the 2025 check: NOT MET. The portfolio stays a FAIL and is closed
| 2025 | Return above T-bills | Sharpe |
|---|---|---|
| Portfolio | +0.5% | 0.70 |
| Portfolio, stress costs | -0.3% | -0.56 |
| Funds (already seen) | +1.7% | 1.26 |
| SPACs (new) | +1.1% | 0.76 |
| Crypto carry (new) | -1.2% | -1.83, one positive month of twelve |

Conditions: return > 0 met; Sharpe >= 0.5 met; CLEAN 2023-2025 Sharpe >= 1 not met (0.53; under stress -0.22). Twelve months say little about a Sharpe ratio: its standard error is about 1.
Leaving crypto out would look better now, but choosing sleeves after seeing the results is what these rules forbid.
Code: `perp.py` had one optional argument added after its own run (for the ETF idea). Undoing it restores the original file hash, and the 2020-2024 crypto results are unchanged.
SPAC data for 2025 come from CRSP's new format; on 2023-2024 it gave -2.2% against -2.1% from the old file, correlation 0.998. SPACs 2025 and crypto carry 2025 are now used; crypto 2026 is unread.
