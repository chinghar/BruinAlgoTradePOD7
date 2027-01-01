# Pressure and heat gaps in the coin network. Rules fixed before the run (2026-12-31)

## Idea
Two slow quantities of a coin: pressure (funding: how much the crowd pays to be long) and heat (dollar volume: how busy it is). Differences between connected bodies drive a flow that evens them out.
A coin under more pressure, or hotter, than its network neighbours should lose value relative to them, and the reverse. The gap fades slowly, so friction is small. Same question as the proposal, asked of
the forces on the oscillators instead of their positions.

## What was already seen
The coin screen of 2021-2022 (reports_coins) showed that plain funding carry and plain volume sorts had gross Sharpe ratios of 2.5 and 2.0 in those years. This idea comes from that. The design screen below is
therefore flattered and only checks costs. The evidence is the test on 2023-2025, which has not been read.

## Rules
- Data, universe, timing, costs, risk model, monthly refits on past data, book, stress and measures: exactly as in reports_coins/PREREG.md with its amendment 1.
- FULL, two signals: pressure gap = z of 7-day funding minus its neighbours' mean z; heat gap = z of log 7-day dollar volume minus its neighbours' mean z. z: across coins that day, clipped at +-3.
- PLAIN, reported beside it: the same two z-scores against all coins, no network. This is close to the known carry and size trades.

## Steps
1. Design, book 2021-2022, at most 2 rounds. Go on only if FULL has both Sharpe ratios >= 1, alpha A t >= 2 or Sharpe >= 1.5, and stress return > 0.
2. One run on 2023-2025. Pass bar, all required: both Sharpe ratios >= 1; alpha A t >= 2; return > 0 in 2023-01..2024-06 and 2024-07..2025-12; stress return > 0; Deflated Sharpe >= 0.95 counting 45 strategies.
3. If 2 passes: one run on 2026: return > 0 and Sharpe >= 0.5.

## Novelty
The user's rule is "novel, at least to your knowledge, in some way". New here: funding and activity as potentials on a coin network, traded through their Laplacian with a friction rule. Carry and size themselves
are known. Beating PLAIN is not required this time, but it is reported in the first line of any result: if FULL does not beat PLAIN, the network is a way of looking at a known effect, not a source of profit.
Known weakness: a perpetual is included if it has a spot pair at any time, also a later one. Seventeenth candidate of this search.

## Amendment 0 (bug fix, before any result was printed)
A suspended coin with zero volume for a week gave an infinite log volume and missing forecasts. Coins without volume in the last 7 days no longer qualify. Missing forecasts now stop the run.

## Design result (book 2021-2022): FAIL. Dropped, 2023+ not read
FULL does not beat PLAIN (t -0.67). FULL net Sharpe 0.63, robust 0.56, alpha A t 0.80, stress 0.03. PLAIN 0.86, 0.76, 1.06, 0.35.
