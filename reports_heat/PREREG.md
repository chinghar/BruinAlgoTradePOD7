# Heat diffusion of earnings news on the TNIC network: rules fixed before the first run

Physics: each earnings surprise is a heat source on the proposal's peer network. The heat equation du/dt = -L u,
with L = I - D^-1/2 W D^-1/2 (proposal eq. 1, TNIC-3 scores), has the solution u = exp(-tau L) s. This is the proposal's "fade" branch.

- Source s: C1's SUE (usable 1 business day after known, kept 3 months), cross-sectionally ranked to [-0.5, 0.5]; 0 if none.
- Universe: C1's (price >= $5, market cap >= NYSE median, one share class per company).
- Network: TNIC year y used from July 1 of y+1; CCM links valid at each month-end.
- HEAT book: quintile long-short on u, sqrt(market cap) weights, monthly, $1 per leg.
- PEER book: the same, but own heat removed (diagonal of the kernel = 0). This isolates what the physics adds.
- BASE: tau = 0, which is C1 itself.
- Costs: 10 bps one-way + 0.25%/yr borrow. Alpha: FF5 + Mom + ST_Rev, Newey-West 6 lags.
- Calibration 1998-2012: tau in {0.25, 0.5, 1, 2, 4}, picked by HEAT net Sharpe. Test 2013-2024: that tau only.

Pass (test period):
1. Makes money: HEAT net Sharpe >= 1.0 at 10 bps, net alpha t >= 2, and net return still positive at 20 bps.
   (Raised from Sharpe 0.5 on the user's instruction, before any run.)
2. Physics contributes: PEER net alpha t >= 2, or HEAT alpha over BASE + factors with t >= 2.
Also reported: 200 networks with node labels shuffled within FF12 sector; 20 bps costs.

Known bias: C1 was selected on 1998-2024, so rule 1 is NOT an unseen test of SUE. Peer diffusion of SUE has not been run
in this repository, so rule 2 is new here, though earnings spillovers between related firms are a known literature topic.

## Amendment 1 (after calibration round 1; 2013-2024 still not run)
Round 1: diffusion adds nothing. PEER alpha t is about -0.6 and about -3.7 over BASE. Peer news is a drag, so the opposite filter is tried.
Round 2 (1998-2012 only), driven overdamped network: a news kick s relaxes with response chi(lambda) per Laplacian mode, u = V chi(lambda) V' s.
- chi: flat (BASE); gap = lambda (u = L s, own news minus peers' news); saturating 1 - exp(-tau lambda), tau in {1, 3}.
- source: SUE; SUE + REV (mean of the two ranks; REV = 3-month change in the FY1 consensus / price, from E14).
- weights: sqrt(ME); sqrt(ME) / trailing 12-month mean of daily volatility.
- Only stocks with their own news are traded. 16 configurations, all logged.
Pick: highest net Sharpe among non-flat chi. The pass rules are unchanged, with BASE = the same source and weights with flat chi.

## Freeze (after round 2, before any 2013-2024 run)
Candidate GAP: source SUE, sqrt(ME) weights, chi = 1 - exp(-3 lambda). Test 2013-2024 once with rules 1 and 2.
Diagnostics (cannot change the pick): 0/20/30 bps, one-month delay, sub-periods, 200 within-FF12 label shuffles, SUE demeaned
by FF12 and by 2-digit SIC (does the text network beat plain industry neutrality?).

## Outcome of GAP on 2013-2024: FAIL
Net Sharpe 0.89 (< 1.0), t over BASE -0.15, below the mean of shuffled networks (1.02). The network adds nothing out of sample. Closed.

## Amendment 2: kicked, damped oscillator in event time (written before it is run on any period)
The proposal's second-order equation, dc(t+1) = a dc(t) - b c(t), applied after an earnings kick rather than to everyday gaps:
- restoring force: q = SUE rank (distance to the new equilibrium); inertia: v = rank of the announcement-window return
  (day before the announcement through the usable day, minus the equal-weight universe); damping: both decay with news age.
- Predicted velocity: score = Bq exp(-age/Tq) q + Bv exp(-age/Tv) v. B and T are fitted on 1998-2012 weekly returns by age (0-12 weeks).
- Book: weekly at the last close of the week, C1 universe as of the last month-end, quintiles of score, sqrt(ME), $1 per leg, same costs.
- Configurations (5): BASE (q, no damping), spring+damping, inertia+damping, both without damping (B averaged over age), full oscillator.
- Pick: highest 1998-2012 net Sharpe among the four physics versions. Then one run on 2013-2024.
Pass: net Sharpe >= 1.0, alpha t >= 2, positive net at 20 bps, and alpha over BASE + factors with t >= 2.
This is the second candidate to use 2013-2024, so a pass there still needs unseen data: 2025 onward from WRDS, run once, frozen.
