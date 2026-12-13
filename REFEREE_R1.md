# REFEREE_R1.md — Independent CLEAN_ROOM Audit

- **Target Workspace**: `nanograv-15yr-beacon-search-2026` (repository root)
- **Audited Commit**: `df005e2` (pre-unblinding freeze commit: `c4cb2c9`)
- **Audit Scope**: Blinding/git provenance, `FREEZE.md`, `ASSUMPTIONS.md`, `GRIEF.md`, `STATUS.md`, `results/*.json`, `src/*.py`, `tests/*.py`, bare `pytest`, raw NANOGrav 15-yr parser audit, independent `J1012+5307` verification, and real-data injection check on `J1909-3744`.

## VERDICT: MINOR REVISION

There are **zero `FATAL` flaws**. Pre-unblinding blinding discipline is intact, all 15 unit/regression tests pass, the NANOGrav 15-yr parser handles all 68 residual files cleanly, the core GP-GLS and Hellings-Downs mathematics are exact, and `GRIEF.md`'s rejection of any technosignature claim on `PSR J1012+5307` is scientifically exemplary. However, five concrete **`MINOR`** defects (including an undisclosed 14/67 harmonic-comb notch blackout, a 1.328x upper-limit calibration/labeling mismatch, and unscripted `GRIEF.md` diagnostics) require targeted disclosure/fixes before final sign-off.

---

## 1. Verified Checks & Receipts (PASS)

1. **Blinding & Freeze Provenance (`PASS`)**:
   - `git diff --stat c4cb2c9..df005e2` confirms **zero** post-freeze modifications to `src/detectors.py`, `src/io.py`, `src/pipeline.py`, `src/controls.py`, `src/simulation.py`, `FREEZE.md`, `ASSUMPTIONS.md`, or `results/controls_summary.json`.
   - `results/unblinded_results.json` records `"git_sha": "c4cb2c9e378bb5847888980c8c205435ea9afbba"`.
2. **Test Suite (`PASS`)**:
   - `.venv/bin/pytest -v`: **15 passed in 4.20s** (0 failures, 0 skips).
3. **Headline Numbers Verified Against `results/*.json` (`PASS`)**:
   - Included pulsars: **67/68** (`J0614-3329` excluded per frozen cut: `span = 881.5 d < 1000.0 d`).
   - Artificial beacons (comb/chirp/pulse-train/prime): **0/67** confirmed detections (see `MINOR-1` for harmonic-comb coverage caveat).
   - Reported `sinusoid_ul999_ns`: best **`16.390 ns`** (`PSR J1909-3744`), median **`175.064 ns`**, p10 **`59.410 ns`**, p90 **`788.612 ns`** (see `MINOR-2` for 54% vs 95% calibration).
   - 4,200-trial controls (`results/controls_summary.json`): `2,000` nulls (`1,000` phase-scrambled + `1,000` time-shuffled), `2,000` injections (`400`/class; TPR at `1%` FPR = `100.0%` sinusoid/comb/chirp, `98.5%` pulse train, `99.75%` prime), `200` 24-pulsar Detector C trials (`0.0%` localized false veto, `100.0%` recall on monopole/dipole/HD).
4. **Parser Audit on Raw NANOGrav 15-yr v2.1.0 Data (`PASS`)**:
   - All 68 `*avg*.res` files match one of two headers (4-column without `avg_white_residual`, 5-column with `avg_white_residual`); `src/io.py:parse_residual_file` parses both accurately, and 0/68 files have duplicate MJDs within `1e-4` days.
   - All 68 residual files map 1-to-1 to `.par` files in `narrowband/par`; the 8 extra `.par` files (`B1937+21ao/gbt`, `J1600-3053gbt`, `J1643-1224gbt`, `J1713+0747ao/gbt`, `J1903+0327ao`, `J1909-3744gbt`) are telescope-split sub-solutions correctly ignored.
5. **Independent Verification of `PSR J1012+5307` (`PASS`)**:
   - Frozen grid peak: `chi2 = 36.6251`, `P = 224.4886 d`, `A = 470.86 ns` (exact match).
   - Refined peak: `chi2 = 37.6500`, `P = 223.707 d` (`GRIEF.md`: `223.69 d`), `A = 473.39 ns` (`GRIEF.md`: `473.3 ns`), `0.112` Fourier bins (`0.44%`) from Venus's sidereal period (`224.701 d`).
   - Clean spectrum: `mean = 1.141`, `median = 0.496`, next independent peak = `12.057`; `avg_white_residual` at $f_{\text{ref}}$: `chi2 = 0.3820`.
   - Four-quarter coherence independently reproduced: Q1 (`A=604.0 ns, phi=+0.640 rad, chi2=10.35`), Q2 (`399.8 ns, +1.020, 6.79`), Q3 (`304.1 ns, +0.974, 8.65`), Q4 (`697.6 ns, +0.698, 18.15`).
   - `GRIEF.md`'s classification as an unexplained narrowband astrophysical/instrumental candidate (NOT a technosignature) is sound.

---

## 2. FATAL Items

None.

---

## 3. MINOR Items (Required Disclosures / Fixes)

### MINOR-1: Harmonic-Comb Detector Blinded on 14/67 Pulsars (Undisclosed Coverage Gap)
- **Receipt**: `src/detectors.py:256-276, 343-370`, `results/unblinded_results.json`, `GRIEF.md:60`, `STATUS.md:15`.
- **Detail**: `build_notch_mask` notches $\{1, 2, 3, 4\}\,\text{yr}^{-1} \pm 2/T$. For any pulsar with `span_days < 4 * 365.25 = 1461.0 d`, adjacent notch bands overlap ($4/T > 1/\text{yr}$), creating a contiguous blackout over `[1/yr - 2/T, 4/yr + 2/T]` that completely covers the entire 3-harmonic comb fundamental band `[2/T, (1/30)/3]`. Consequently, **14/67 pulsars (20.9%)** (`J0406+3039`, `J0509+0856`, `J0605+3757`, `J0610-2100`, `J1012-4235`, `J1630+3734`, `J1705-1903`, `J1719-1438`, `J1730-2304`, `J1751-2857`, `J1802-2124`, `J1811-2405`, `J1843-1113`, `J2124-3358`; spans `1228.5–1360.2 d`) have `comb_max_chi2 == 0.0` and `comb_min2_chi2 == 0.0` (0 clean fundamental frequencies evaluated). This escaped pre-unblinding controls because `src/controls.py:56,95` only simulated spans in `[3000, 5200]` days.
- **Required Fix**: Disclose explicitly in `GRIEF.md` and `STATUS.md` that harmonic-comb coverage is **0/53** (with 14 short-span pulsars notched out), while chirp/pulse-train/prime coverage is **0/67**.

### MINOR-2: Upper-Limit Formula Gives a ~54% Detection Threshold, Not a 95% Upper Limit
- **Receipt**: `src/pipeline.py:37-57` (`_compute_95pct_sinusoid_upper_limit_ns`), `GRIEF.md:61-65`, `STATUS.md:15`.
- **Detail**: `src/pipeline.py:56` sets `amp_sec = sqrt(chi2_thresh / med_info)` with `chi2_thresh = 22.4307` (`p99.9`). Setting the noncentrality parameter $\lambda = A^2 I_A = 22.4307$ yields $P(\chi^2_2(22.4307) > 22.4307) = \mathbf{54.24\%}$ detection probability — a ~50% characteristic sensitivity threshold, not a 95% frequentist upper limit (which requires $\lambda_{95} = 39.55$, scaling amplitudes by $\sqrt{39.55 / 22.4307} = \mathbf{1.328\times}$: `21.76 ns` for `J1909-3744`, `232.47 ns` median). Independently confirmed via 20 real-data sinusoid injections into `PSR J1909-3744`:
  - `A = 16.39 ns`: **12/20 (60% TPR)**, median $\chi^2 = 25.33$.
  - `A = 22.00 ns`: **20/20 (100% TPR)**, median $\chi^2 = 39.15$.
  - `A = 30.00 ns`: **20/20 (100% TPR)**, median $\chi^2 = 65.21$.
  Also note a minor docstring typo on `src/pipeline.py:45` (`~0.5 * A^2 * (a + b)/2` vs code `0.5 * (a + b)` on line 51).
- **Required Fix**: Relabel `16.39 ns` / `175.06 ns` explicitly as **~54% (characteristic) detection thresholds at `p99.9`**, OR report the calibrated **95% detection-probability upper limits** (`21.76 ns` best / `232.47 ns` median), and fix the function name/docstring in `src/pipeline.py`.

### MINOR-3: Extended `GRIEF.md` Diagnostics Are Not Captured in `src/grief_diagnostics.py` / `results/grief_diagnostics.json`
- **Receipt**: `GRIEF.md:23, 27-38, 44`, `src/grief_diagnostics.py`, `results/grief_diagnostics.json`.
- **Detail**: Key diagnostics reported in `GRIEF.md` — `J1012+5307`'s refined peak (`P = 223.69 d`, `A = 473.3 ns`, `chi2 = 37.65`), 4-quarter split, 3-kernel comparison (`39.66` / `45.24`), joint GP+sinusoid REML $\Delta\ln\mathcal{L} = +25.24$, `avg_white_residual` $\chi^2 = 0.38$, `n=200` parametric GP & whitened-permutation nulls (`max = 22.12` / `20.34`), and `J0437-4715`'s clean-spectrum mean (`5.16`) / excess fraction (`19.88%`) — are absent from `src/grief_diagnostics.py` and `results/grief_diagnostics.json`. While our independent check verified the core `J1012+5307` numbers, they cannot be reproduced by running `.venv/bin/python -m src.grief_diagnostics`.
- **Required Fix**: Fold these extended checks into `src/grief_diagnostics.py` and regenerate `results/grief_diagnostics.json` so every number in `GRIEF.md` has a committed script + JSON receipt.

### MINOR-4: Un-collapsed Same-Day Sub-Epoch TOAs Suppress Real-Array `ls_max_chi2` (Conservative Bias)
- **Receipt**: `src/io.py:189`, `results/unblinded_results.json`.
- **Detail**: `parse_residual_file` collapses duplicate MJDs only within `1e-4` days (8.6 s), leaving multi-band same-day TOAs separated by `0.005–0.01 d` (7–15 min) un-collapsed (e.g., `J2234+0944`: 165/235 consecutive pairs have $\Delta t < 1$ d with `DMX`-induced anti-correlation `r = -0.18`). Fitting `efac` to intra-day scatter while `DMX` suppresses day-to-day scatter pushes `mean(chi2)` well below `2.0` (`0.16` in `J2234+0944` and `J1312+0051`; `0.98` in `J1909-3744`), yielding a 67-pulsar real median `ls_max_chi2` of **`4.43`** vs the synthetic null median of **`11.39`**. (Collapsing `J2234+0944` to 1-day epochs restores `mean(chi2) = 1.20` and `ls_max_chi2 = 5.24` vs `0.71`.) This is **strictly conservative** on FPR and upper limits, but should be disclosed in `GRIEF.md` §2.

### MINOR-5: Secondary Code & Control Hygiene Items
1. **Chirp reference-epoch shift in Detector C (`src/detectors.py:602-603`, `src/pipeline.py:167-178`)**: When `fdot_cpd2 != 0`, shifting `t` to `t_glob = t - t_ref_global` without shifting `freq_cpd` by `fdot * (t_ref_global - gp.t_mean)` alters the instantaneous frequency at the pulsar's mean epoch. Had **zero impact** on the NANOGrav 15-yr run (`tested_fdot_cpd2 == 0.0` for all 3 surviving `p999` candidates), but should be fixed with a pytest regression test.
2. **Fixed GP params in Detector C control suite (`src/controls.py:170`)**: `_run_spatial_veto_batch` uses true `fixed_params=(1.0, 0.05e-6, 0.5e-6, 450.0)` instead of REML-fitted GPs as in `pipeline.py:97` (partially mitigated by `tests/test_detectors.py:162,180`, which tests Detector C with REML-fitted GPs).
3. **Comb masking by single sinusoid (`src/detectors.py:363-370`)**: `comb_min2_chi2` is evaluated at `argmax(comb_sums)` rather than maximized directly, allowing a strong single-frequency sinusoid to mask a moderate multi-harmonic comb at another frequency.
