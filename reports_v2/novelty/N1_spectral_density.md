# Novelty check: N1 spectral density matrix of a small network (purity-gated travelling-wave follower trade)

Date: 2026-12-16. Searched web (arXiv, SSRN, Scholar-indexed pages, GitHub via general web search).

## Queries (5)
1. `cross-spectral density matrix purity stock returns lead-lag trading`
2. `multitaper coherence matrix eigenvector phase lead-lag stocks arXiv`
3. `"spectral density matrix" "density matrix" normalized trace purity time series coherence` (physics/optics name: coherency matrix, degree of polarization)
4. `Hermitian complex PCA Hilbert transform stock returns lead-lag eigenvector phase trading strategy`
5. `frequency-domain lead-lag portfolio cross-spectrum phase follower stocks predictability`

## Three closest works
1. Wilinski, Ikeda, Aoyama, "Complex Correlation Approach for High Frequency Financial Data" (arXiv:1706.06355) — complex (Hilbert) correlation matrix; eigenvector phases show which sectors lead. No trading rule, no purity gate, all frequencies pooled.
2. Souma, "Characteristics of Principal Components in Stock Price Correlation", Front. Phys. 2021 (https://www.frontiersin.org/articles/10.3389/fphy.2021.602944/full) — CHPCA on 445 S&P 500 stocks; lead/lag between sectors; sketches portfolio use, no follower trade.
3. Bennett, Cucuringu, Reinert, "Lead-lag detection and network clustering for multivariate time series" (arXiv:2201.08283) — pairwise lead-lag metrics, directed clusters, US equities; time-domain, not a spectral density matrix.
Also: optics "degree of polarization" of a trace-normalised coherency matrix (https://arxiv.org/pdf/1408.0312) is the same mathematical object (purity of S/trS) for n=2,3.

## What is different here
We found no prior work that estimates a multitaper cross-spectral matrix at a red-noise-significant peak for a 5-8 stock residual network, normalises it to a density matrix, gates on purity against a day-shuffle null, and trades followers on the leaders' phase-lagged moves.

## Grade: N1
The mathematics (complex correlation eigenvector phases; purity of a coherency matrix) is known in finance/physics; we found no use as a trading signal. The combination is the claim.
