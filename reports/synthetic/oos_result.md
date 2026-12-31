# Out-of-sample result, 2015-01-01 to 2024-12-31

**SYNTHETIC DATA. These numbers say nothing about real markets.**

Frozen pipeline, run once. Net of 10 bps one-way. 520 weeks.

1. Structure: β-on-λ̄ slope 0.0572, NW t 72.31; â 0.2815 (no-predictability value 0.1429); underdamped-share slope 0.000: **PASS**
2. Beats baselines 1–3: b1_first_order mean diff 0.00158 (NW t 4.14); b2_panel mean diff 0.00069 (NW t 1.86); b3_own_reversal mean diff 0.02311 (NW t 36.31): **FAIL**
3. Network matters: net Sharpe 13.346 vs 95th pct maslov_sneppen 12.895 (100 draws), erdos_renyi 12.960 (100 draws): **PASS**
4. Economically real: net Sharpe 13.346, alpha 0.01945 (NW t 38.55): **PASS**

**Overall: FAIL.** Supplementary HLZ alpha t ≥ 3: True.

Structure passes but a trading test fails: a structural finding without a trading edge (§2.8).
