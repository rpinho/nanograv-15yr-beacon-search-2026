# LAUNCH_FACTS — Verified Public Numbers & Receipts

All numbers below are verified directly against `results/controls_summary.json`, `results/unblinded_results.json`, `results/grief_diagnostics.json`, `GRIEF.md`, and `REFEREE_R2.md`.

## Attribution & Review Status
- **Author**: Ricardo Pinho (ORCID `0009-0006-2744-2599`)
- **GitHub Repository**: https://github.com/rpinho/nanograv-15yr-beacon-search-2026
- **Zenodo DOI**: https://doi.org/10.5281/zenodo.25159356 (Concept DOI: `10.5281/zenodo.25159355`)
- **AI-Assistance Disclosure**: Directed by Ricardo Pinho; analysis and independent blind `CLEAN_ROOM` refereeing performed by AI agents; numbers reproduced bit-for-bit from a fresh clone. Not externally peer-reviewed.
- **Referee Status**: Blind `CLEAN_ROOM` R2 `VERDICT: ACCEPT` (`REFEREE_R2.md`, 0 FATAL, 0 MINOR remaining; `17/17` pytest passing; fresh-clone bit-for-bit exact match across all 67 pulsars).
- **Upstream Data Credit**: NANOGrav 15-Year Data Set `v2.1.0` (Agazie et al. 2023, *ApJL*, 951, L9; Zenodo `10.5281/zenodo.16051178`, SHA-256 `91476bf20d4c8baa9f5ad39c6e114b581478a5a7e269876489cafc8f62c5708f`).

## Core Quantitative Results
- **Pulsars analyzed**: `67 / 68` (`PSR J0614-3329` excluded per frozen cut `span = 881.5 d < 1000.0 d`).
- **Pre-unblinding control suite (`results/controls_summary.json`)**:
  - `2,000` synthetic null trials + `2,000` planted-beacon injections (`98.5%–100.0%` TPR at 1% FPR) + `200` 24-pulsar array spatial-veto trials (`0.0%` false veto on localized beacons; `100.0%` veto recall on monopole, dipole, and Hellings-Downs common modes).
- **Artificial technosignature detections**:
  - Harmonic comb (Detector A): **`0 / 53`** (`14 / 67` short-span pulsars notched out by overlapping annual notches).
  - Linear chirp, narrow-duty-cycle pulse train, and prime-interval beacon (Detector B): **`0 / 67`**.
- **Calibrated 95% continuous narrowband amplitude upper limits** ($P \in [30\,\text{d}, \min(T/2, 2500\,\text{d})]$, $\chi^2_{\text{th}} = 22.4307$, $\lambda_{95} = 39.55$):
  - Best (`PSR J1909-3744`): **`21.76 ns`** (54.2% characteristic threshold: `16.39 ns`)
  - 10th percentile: **`78.89 ns`** (characteristic: `59.41 ns`)
  - Median (67 pulsars): **`232.47 ns`** (characteristic: `175.06 ns`)
  - 90th percentile: **`1047.20 ns`** (characteristic: `788.61 ns`)
- **Three `p99.9` candidates audited in `GRIEF.md`**:
  1. `PSR J1923+2515` (`pulse_max_chi2 = 23.71`, $P = 68.21\,$d) — **REJECTED** (heavy-tail outliers, excess kurtosis `+7.12`, below null max `24.79`).
  2. `PSR J0437-4715` (`ls_max_chi2 = 34.15`, $P = 75.49\,$d) — **REJECTED** (non-stationary transient: first half `34.40` vs second half `0.79`; collapses to `13.88` under Matérn-1/2 GP).
  3. `PSR J1012+5307` (`ls_max_chi2 = 36.63` frozen / `37.65` refined, $P = 223.69\,$d, $A = 473.3\,\text{ns}$, joint REML $\Delta\ln\mathcal{L} = +25.24$) — **Survives all internal grief tests** (achromatic 858/1473 MHz, 15.5-yr 4-quarter phase coherence, outlier-proof, 3 GP kernels, localized), **NOT a technosignature** (pure single sinusoid, `0.45%` from Venus's `224.701 d` period, absorbed by NANOGrav 30-bin MAP `avg_white_residual` $\chi^2 = 0.382$, degenerate with $\sim 0.06\,M_{\text{Moon}}$ circumbinary body or GBT systematic; needs EPTA/IPTA check).

## Key Caveats (Never Omit)
1. Harmonic-comb coverage is strictly `53 / 67` pulsars (`14` short-span pulsars notched out).
2. Search is blind to periods shorter than `30 d` ($f > 386\,\text{nHz}$).
3. Same-day multi-band TOAs separated by `7–15 min` make the real-data median `ls_max_chi2 = 4.43` conservative relative to the synthetic null median `11.39`.
4. `PSR J1012+5307` is an unconfirmed single-dataset narrowband residual anomaly, NOT a confirmed planet or technosignature.
