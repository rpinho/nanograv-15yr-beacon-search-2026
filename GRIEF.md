# GRIEF.md — Harsh Referee Attack on Our Own Unblinded Results

This document attacks our own blind search results (`results/unblinded_results.json`, `results/grief_diagnostics.json`) as the harshest pulsar-timing and SETI referee would. Every number below is reproduced directly by `.venv/bin/python -m src.pipeline --unblind` and `.venv/bin/python -m src.grief_diagnostics`.

---

## 1. Harsh Verdict on the Three Surviving `p999` Candidates

Our frozen pipeline included **67/68** NANOGrav 15-year pulsars (`J0614-3329` excluded per frozen cut `span = 881.5 d < 1000.0 d`), flagged 6 pulsars at `p99`, and flagged **3 pulsars** at `p999` that survived Detector C's cross-pulsar spatial veto (`J1923+2515`, `J0437-4715`, `J1012+5307`). Here is what happens when we attack all three:

### Attack 1A: `PSR J1923+2515` (`pulse_max_chi2 = 23.71`, $P = 68.21\,$d) — **REJECTED (Heavy-Tail Outliers)**
- **Failure**: `J1923+2515`'s whitened residuals have severe non-Gaussian heavy tails (**excess kurtosis = `+7.12`**, `max |z| = 5.31`, 2 epochs $> 4\sigma$).
- `pulse_max_chi2 = 23.71` is **below** our 2,000-trial synthetic Gaussian null maximum (`24.79`) and only barely above `p99.9` (`22.83`). Across $67 \times 5 = 335$ pulsar-detector tests, $\sim 0.34$ borderline `p99.9` excursions are expected by chance.
- `ls_max_chi2 = 7.02` (clean spectrum mean `1.62`, median `1.27`, `0.0% > 10`).
- **Verdict**: False alarm driven by heavy-tailed residuals + trials factor. **Dead.**

### Attack 1B: `PSR J0437-4715` (`ls_max_chi2 = 34.15`, `chirp_max_chi2 = 35.23`, $P = 75.49\,$d) — **REJECTED (Non-Stationary Transient + Short-Timescale Red Noise)**
- **Fatal Failure #1 (Time-Split Incoherence)**:
  - First half (`MJD 57222–57935`, 52 epochs): $\Delta\chi^2 = 34.40$, $A = 214.2\,\text{ns}$, $\phi = +1.00\,\text{rad}$.
  - Second half (`MJD 58249–58958`, 57 epochs): **$\Delta\chi^2 = 0.79$**, $A = 28.7\,\text{ns}$, $\phi = +2.52\,\text{rad}$.
- **Fatal Failure #2 (Collapses Under Flexible Red-Noise Kernels)**:
  - Under Matérn-1/2 ($\tau = 10.7\,$d, REML $\log\mathcal{L} = 1482.52$ vs Matérn-3/2 `1466.69`, $\Delta\ln\mathcal{L} = +15.8$), $\Delta\chi^2$ at the refined peak (`75.75 d`) **collapses from `34.83` to `13.88`** (`14.10` under 60-mode free-slope power-law GP, $\gamma = 0.20$).
- **Fatal Failure #3 (Broadband Excess & Heavy Tails)**:
  - Clean spectrum `mean chi2 = 5.16` (vs ideal `2.0`), `19.88%` of frequencies exceed $\chi^2 > 10$ (30$\times$ higher than ideal `0.67%`); excess kurtosis `+3.22` (`max |z| = 4.56`); dropping top 5 outliers reduces $\Delta\chi^2$ to `24.55`.
- **Verdict**: Non-stationary early-epoch VLA residual artifact / short-timescale broadband noise. **Dead.**

### Attack 1C: `PSR J1012+5307` (`ls_max_chi2 = 36.63`, refined peak `37.65` at $P = 223.69\,$d, $A = 473.3\,\text{ns}$) — **SURVIVES INTERNAL TESTS, BUT CANNOT BE CLAIMED AS A TECHNOSIGNATURE**
Unlike `J1923+2515` and `J0437-4715`, **`J1012+5307` survived every single internal grief test in `results/grief_diagnostics.json`**:
1. **Isolated narrowband peak**: Clean spectrum `mean chi2 = 1.14`, `median = 0.50`, `1.17% > 10`; next-highest independent peak anywhere in `[2/T, 1/30 d^{-1}]` is `12.06`.
2. **Per-pulsar exact-cadence nulls (`n = 200`)**: Parametric GP Gaussian null `p99 = 21.52`, `max = 22.91`; whitened-permutation null `p99 = 19.85`, `max = 25.44`. Real peak = `36.63` (refined `37.65`).
3. **3-Kernel robustness**: Survives across Matérn-3/2 ($\gamma = 4$: `37.65`, REML `8195.86`), NANOGrav-style 60-mode free-slope power-law GP ($\gamma = 1.91$: `39.67`, REML `8188.88`), and Matérn-1/2 ($\gamma = 2$: `45.24`, REML `8174.44`). Joint GP+sinusoid REML gain is **$\Delta\ln\mathcal{L} = +25.24$** ($2\Delta\ln\mathcal{L} = +50.47$).
4. **Outlier-proof**: Leave-top-1/3/5-outliers-out jackknife yields `36.92 / 36.45 / 37.35`.
5. **Achromatic (rules out $\nu^{-2}$ DM leakage)**: Low band (`858 MHz`, 323 epochs): $A = 435.8\,\text{ns}$, $\phi = +0.812\,\text{rad}$, $\chi^2 = 31.10$; High band (`1473 MHz`, 324 epochs): $A = 592.0\,\text{ns}$, $\phi = +0.716\,\text{rad}$, $\chi^2 = 15.88$. (A $\nu^{-2}$ DM signal would be $2.95\times$ larger at 858 MHz than at 1473 MHz.)
6. **15.5-year phase coherence across 4 independent quarters (25.3 cycles)**:
   - Q1 (2004–2008): $A = 603.8\,\text{ns}$, $\phi = +0.636\,\text{rad}$, $\chi^2 = 10.34$
   - Q2 (2008–2012): $A = 399.7\,\text{ns}$, $\phi = +1.019\,\text{rad}$, $\chi^2 = 6.79$
   - Q3 (2012–2016): $A = 304.1\,\text{ns}$, $\phi = +0.974\,\text{rad}$, $\chi^2 = 8.65$
   - Q4 (2016–2020): $A = 697.5\,\text{ns}$, $\phi = +0.702\,\text{rad}$, $\chi^2 = 18.15$
7. **Localized (not a clock/ephemeris/GW array common mode)**: Detector C gives `monopole_pval = 0.70`, `dipole_pval = 0.22`, `hd_zscore = +0.67`, `other_excess_frac = 0.0`.

**YET A HARSH REFEREE MUST STILL REJECT ANY TECHNOSIGNATURE CLAIM ON `J1012+5307` FOR FOUR REASONS**:
1. **Zero artificial-modulation signature**: Pure single-frequency sinusoid (`comb_min2_chi2 = 0.41`, `chirp_gain = -3.50`, `pulse_max_chi2 = 13.25`, `prime_max_chi2 = 13.98`), degenerate with a $\sim 0.0007\,M_\oplus$ ($\sim 0.06\,M_{\text{Moon}}$) circumbinary companion at $a \approx 0.91\,\text{AU}$ or a narrowband instrumental/timing-model systematic.
2. **Proximity to Venus's sidereal period ($224.701\,$d)**: Refined peak $P = 223.69\,$d is within **0.114 Fourier bins** (`0.449%`) of Venus's orbital period (`224.701 d`).
3. **Absorbed by NANOGrav's 30-bin MAP red-noise realization (`avg_white_residual`: $\chi^2 = 0.382$)**: Because $f = 25.36/T < 30/T$, NANOGrav's published `avg_white_residual` absorbs this mode; `J1012+5307` is independently noted in the literature (Agazie et al. 2023; Nitu et al. 2024) for anomalous high-frequency achromatic red noise.
4. **Single-telescope (GBT) dataset**: Independent confirmation in EPTA DR2 / IPTA at $P = 223.69\,$d with matching phase is required before claiming an astrophysical companion, let alone a technosignature.

---

## 2. Methodological Weaknesses & Coverage Gaps Disclosed

1. **Harmonic-Comb Short-Span Notch Blackout (`14/67` pulsars, `MINOR-1`)**: Because `build_notch_mask` masks $\{1, 2, 3, 4\}\,\text{yr}^{-1} \pm 2/T$, any pulsar with `span_days < 4 * 365.25 = 1461.0 d` has overlapping adjacent annual notches ($4/T > 1/\text{yr}$), blacking out the entire 3-harmonic fundamental band `[2/T, (1/30)/3]`. Consequently, **14/67 pulsars** (`J0406+3039`, `J0509+0856`, `J0605+3757`, `J0610-2100`, `J1012-4235`, `J1630+3734`, `J1705-1903`, `J1719-1438`, `J1730-2304`, `J1751-2857`, `J1802-2124`, `J1811-2405`, `J1843-1113`, `J2124-3358`; spans `1228.5–1360.2 d`) have `comb_max_chi2 == 0.0` (0 clean fundamental frequencies evaluated). Our harmonic-comb null result is strictly **0/53 pulsars** (while chirp, pulse-train, and prime-interval coverage is **0/67 pulsars**).
2. **Conservative Same-Day Multi-Band TOA Suppression (`MINOR-4`)**: `parse_residual_file` collapses duplicate MJDs only within `1e-4` days (8.6 s), leaving multi-band same-day TOAs separated by `0.005–0.01 d` (7–15 min) un-collapsed. Under `DMX`-induced anti-correlation between simultaneous bands, fitting `efac` to intra-day scatter suppresses `mean(chi2)` below `2.0` on several pulsars (e.g., `J2234+0944`, `J1312+0051`), giving a 67-pulsar real median `ls_max_chi2 = 4.43` vs synthetic null median `11.39`. This bias is **strictly conservative** (it lowers false-positive rates and makes our upper limits conservative).
3. **Harmonic-Comb `comb_min2_chi2` Evaluated at `argmax(comb_sums)` (`MINOR-5`)**: In `detector_a_gp_ls_comb`, `comb_min2_chi2` is evaluated at the frequency maximizing `comb_sums = sum_{k=1}^3 chi2(k f_0)` rather than maximized independently; a dominant single-frequency sinusoid could theoretically mask a moderate multi-harmonic comb at a different fundamental frequency.
4. **Detector C Control Suite Fixed GP Parameters (`MINOR-5`)**: `_run_spatial_veto_batch` in `src/controls.py` used fixed true GP parameters for computational speed across 200 24-pulsar arrays (complemented by REML-fitted GP validation in `tests/test_detectors.py`). The `fdot` global reference-epoch frequency shift in `detector_c_spatial_veto` was fixed post-R1 and locked by `test_detector_c_chirp_reference_epoch_invariance` (zero impact on NANOGrav 15-yr where `tested_fdot_cpd2 == 0.0` for all 3 surviving `p999` candidates).
5. **Epoch-averaged residuals discard full timing-model covariance ($M$)**: Only a constant offset `[1]` is marginalized; near $f \to 0$ and $1/\text{yr}$, timing-model transmission dips reduce sensitivity.
6. **Synthetic Gaussian nulls vs real heavy-tailed pulsars**: Real pulsars with high excess kurtosis (`J0437-4715`, `J1923+2515`) require per-pulsar whitened-permutation nulls and jackknife checks. Also, FFT phase-scrambling in index space preserves strong narrowband spikes already present in `|W_fft|`, so whitened-permutation and parametric GP nulls are strictly preferred for per-pulsar significance of detected candidates.
7. **Search band cutoff ($P \ge 30\,$d)**: Blind to modulations faster than $P = 30\,$d ($f > 386\,\text{nHz}$).

---

## 3. Bottom-Line Scientific Conclusion

- **Artificial technosignature detections**:
  - Harmonic comb (Detector A): **0 / 53 pulsars** (`14/67` short-span pulsars notched out; see §2.1).
  - Linear chirp, narrow-duty-cycle pulse train, and prime-interval beacon (Detector B): **0 / 67 pulsars**.
- **Continuous narrowband timing-residual amplitude upper limits** ($P \in [30\,\text{d}, \min(T/2, 2500\,\text{d})]$, at empirical `p99.9` threshold $\chi^2_{\text{th}} = 22.4307$):
  - **Calibrated 95% detection-probability upper limits** ($\lambda_{95} = 39.55$, scale $1.3279\times$ characteristic threshold):
    - Best pulsar: **21.76 ns** (`PSR J1909-3744`)
    - 10th percentile: **78.89 ns**
    - Median across 67 pulsars: **232.47 ns**
    - 90th percentile: **1047.20 ns**
  - **Characteristic (~54.2% detection probability) sensitivity thresholds** ($\lambda = \chi^2_{\text{th}} = 22.4307$):
    - Best pulsar: **16.39 ns** (`PSR J1909-3744`) | p10: **59.41 ns** | Median: **175.06 ns** | p90: **788.61 ns**.
- **Single surviving narrowband anomaly requiring external (EPTA/IPTA) follow-up**: `PSR J1012+5307` at $P = 223.69\,$d ($A = 473.3\,\text{ns}$, $\Delta\chi^2 = 36.63$ frozen / `37.65` refined, $\Delta\ln\mathcal{L} = +25.24$) — achromatic, 15.5-year phase-coherent across all 4 quarters, outlier-proof, and spatially localized, **but** a pure single sinusoid within `0.45%` of Venus's orbital period and degenerate with a $\sim 0.06\,M_{\text{Moon}}$ circumbinary body or GBT systematic.
