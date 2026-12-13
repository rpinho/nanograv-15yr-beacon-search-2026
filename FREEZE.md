# FREEZE.md — Pre-Unblinding Analysis Freeze

- **Status**: FROZEN PRIOR TO UNBLINDING (zero real NANOGrav 15-year timing residual statistics have been computed prior to this commit).
- **Dataset**: The NANOGrav 15-Year Data Set, Public Release `v2.1.0` (Zenodo DOI: `10.5281/zenodo.16051178`, archive `NANOGrav15yr_PulsarTiming_v2.1.0.tar.gz`, 638,719,668 bytes).
- **Input Files**: Narrowband epoch-averaged post-fit un-whitened timing residuals (`residuals/*_NG15yr_nb.avg.res`, columns `avg_MJD`, `avg_residual(us)`, `avg_uncertainty(us)`) paired with narrowband timing solutions (`narrowband/par/*.par`).

---

## 1. Frozen Pulsar Sample Selection Cuts
All 68 millisecond pulsars in `NANOGrav15yr_PulsarTiming_v2.1.0` are eligible. A pulsar is included if and only if:
1. A matching `.par` file exists with valid J2000 sky coordinates (`RAJ`/`DECJ` or `ELONG`/`ELAT`).
2. `n_epochs >= 30` distinct epoch-averaged TOAs (after collapsing duplicate MJDs within `1e-4` days via inverse-variance weighting).
3. `span_days >= 1000.0` days (baseline $\ge 2.74$ years).

All excluded pulsars (if any) are logged explicitly with exact exclusion reasons.

---

## 2. Frozen Detectors & Hyperparameters (`src/detectors.py`)
Every pulsar is modeled with a per-pulsar Matérn-3/2 red-noise + EFAC/EQUAD white-noise Gaussian Process $C(\text{EFAC}, \text{EQUAD}, A_{\text{red}}, \tau_{\text{red}})$ fitted via exact REML marginal likelihood, yielding whitening + floating-mean projection operator $W = P_\perp L^{-1}$.

1. **Detector A — GP-GLS Lomb-Scargle + Harmonic Comb (`detector_a_gp_ls_comb`)**:
   - Search band: $f \in [\max(2/T, 1/2500\,\text{d}^{-1}),\, 1/30\,\text{d}^{-1}]$, oversampling $4\times$ ($\Delta f = 1/(4T)$).
   - Notch mask: $\{1, 2, 3, 4\}\,\text{yr}^{-1} \pm 2/T$, plus per-pulsar binary orbital harmonics $k/P_b \pm 2/T$ ($k=1\dots 5$) whenever `PB` is present in the `.par` file.
   - Primary statistics: `ls_max_chi2` (stationary narrowband sinusoid) and `comb_min2_chi2` (sum of 2nd and 3rd strongest harmonics at $f_0, 2f_0, 3f_0$, guarding against pure single-sinusoid leakage).

2. **Detector B — Matched-Filter Chirp, Pulse-Train & Prime-Interval (`detector_b_chirp_pulsetrain_prime`)**:
   - **B1 (Linear Chirp)**: $\dot{f} \in \{\pm 1, \dots, \pm 6\} \times 2/T^2$ (non-zero drift of $2\text{--}12$ Fourier bins over span $T$), frequency spacing $1/(2T)$, same notch mask. Primary statistic: `chirp_max_chi2`.
   - **B2 (Narrow-Duty-Cycle Pulse Train)**: Periodic Gaussian pulse train with duty cycles $d \in \{0.06, 0.12\}$, periods $P \in [\max(40\,\text{d}, 1/f_{\max}), \min(T/3, 1/f_{\min})]$, outlier leverage guard `min_pulse_hits >= 5` and `max_single_point_share <= 0.25`. Primary statistic: `pulse_max_chi2`.
   - **B3 (Prime-Interval Aperiodic Beacon)**: Impulse sequence at prime multiples `PRIMES_12 = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37]` of $\Delta t_0 \in [25\,\text{d}, \max(35\,\text{d}, T/22)]$ (140 log-spaced grid points), pulse width $\max(12\,\text{d}, 0.30\,\Delta t_0)$, requiring `>= 6` covered primes and `max_single_point_share <= 0.25`. Primary statistic: `prime_max_chi2`.

3. **Detector C — Cross-Pulsar Spatial-Correlation Veto (`detector_c_spatial_veto`)**:
   - Evaluated at global reference epoch `MJD 56000.0` on every pulsar triggering any `p99` threshold (plus top-5 by `ls_max_chi2`).
   - Leave-one-out array tests (excluding target pulsar):
     - Monopole (clock error): veto if $p_{\text{mono}} < 10^{-3}$.
     - Dipole (solar-system ephemeris): veto if $p_{\text{dip}} < 10^{-3}$.
     - Hellings-Downs (GW background/CW): veto if $|Z_{\text{HD}}| > 3.5$.
     - Multi-pulsar excess fraction: veto if $> 15\%$ of other pulsars have $\Delta\chi^2_j(f^*) > 9.21$ ($p < 0.01$).

---

## 3. Frozen Control Pass Gates & Empirical Thresholds (`results/controls_summary.json`)
All gates PASSED prior to freeze (`2,000` null trials = `1,000` whitened phase-scrambled + `1,000` time-shuffled; `2,000` planted-beacon injections = `400` per class; `200` 24-pulsar array veto trials):

| Metric | Null Median | Null p99 (1% FPR) | Null p99.9 (0.1% FPR) | Null Max (2k) | Planted Injection TPR @ 1% FPR | Planted Injection TPR @ 0.1% FPR |
|---|---:|---:|---:|---:|---:|---:|
| `ls_max_chi2` | 11.39 | **18.79** | **22.43** | 23.33 | **100.0%** (sinusoid) | **100.0%** |
| `comb_min2_chi2` | 6.63 | **13.51** | **15.67** | 20.22 | **100.0%** (comb) | **100.0%** |
| `chirp_max_chi2` | 14.31 | **21.75** | **24.30** | 26.15 | **100.0%** (chirp) | **100.0%** |
| `pulse_max_chi2` | 13.65 | **20.07** | **22.83** | 24.79 | **98.5%** (pulse train) | **96.25%** |
| `prime_max_chi2` | 11.73 | **19.77** | **24.85** | 31.53 | **99.75%** (prime) | **99.50%** |

**Detector C Spatial Veto Validation (`n = 200` 24-pulsar arrays)**:
- Localized single-pulsar beacon false-veto rate: **0.0%** (0/50; gate $\le 5\%$).
- Monopole (clock) veto recall: **100.0%** (50/50; gate $\ge 95\%$).
- Dipole (ephemeris) veto recall: **100.0%** (50/50; gate $\ge 95\%$).
- Hellings-Downs (GW) veto recall: **100.0%** (50/50; gate $\ge 95\%$).

---

## 4. Frozen Discovery vs Upper-Limit Decision Rule
- With $N_{\text{psr}} \approx 68$ pulsars and 5 detector statistics, the expected number of `p99` flags under a pure null array is $\sim 3.4$ pulsars, and the expected number of `p99.9` flags under a pure null array is $\sim 0.34$ pulsars.
- **Candidate anomaly**: Any pulsar exceeding the empirical `p99.9` threshold AND surviving Detector C (`is_vetoed_common_mode == False`) is flagged as a surviving candidate requiring chromatic ($\nu^{-2}$) sub-band verification and leave-one-TOA-out jackknife testing (documented in `GRIEF.md`).
- **Array-wide confirmed technosignature**: Requires surviving Detector C, surviving leave-one-TOA-out jackknife, surviving chromatic DM check, AND exceeding a Bonferroni-corrected significance ($p_{\text{emp}} < 0.01 / (5 N_{\text{psr}}) \approx 3 \times 10^{-5}$, or $\Delta\chi^2$ clearly above the 2,000-trial null maximum).
- **Null result**: Report exact per-pulsar scores, array maxima, any `p99`/`p999` flags with Detector C diagnostics, and band-averaged continuous narrowband timing-residual amplitude upper limits (in nanoseconds).
