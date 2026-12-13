# REFEREE_R2.md — Scoped R2 Verification Pass

- **Target Workspace**: `nanograv-15yr-beacon-search-2026` (repository root)
- **Audited Commits**: `127442e` (R1 fixes) and `17c6e56` (`HEAD`, R2 fresh-clone verification record)
- **Scope**: Verify resolution of `MINOR-1` through `MINOR-5` from `REFEREE_R1.md`, inspect `git diff df005e2..127442e`, check JSON/Markdown consistency, and run bare `pytest`.

## VERDICT: ACCEPT

All five `MINOR` items from `REFEREE_R1.md` have been completely and accurately resolved, with **zero remaining `FATAL` or `MINOR` blockers**.

---

## Verification Matrix (`MINOR-1` .. `MINOR-5`)

| Item | Status | Exact R2 Receipt |
|---|---|---|
| **MINOR-1** (14/67 harmonic-comb blackout) | **RESOLVED** | `results/unblinded_results.json` explicitly logs `n_comb_evaluated: 53`, `n_comb_notched_out: 14`, and all 14 pulsar names. `GRIEF.md` (§2.1, §3) and `STATUS.md` accurately report **0/53** for harmonic comb and **0/67** for chirp/pulse-train/prime. |
| **MINOR-2** (54% vs 95% UL calibration) | **RESOLVED** | `src/pipeline.py` implements `_solve_ncx2_lambda` and `_compute_sinusoid_limits_ns` returning both `char54_ns` (`16.39 ns` best / `175.06 ns` median) and calibrated `ul95_ns` (`21.76 ns` best / `232.47 ns` median, `scale_vs_char54 = 1.327908`), fixes the docstring typo, records both in `results/unblinded_results.json`, `GRIEF.md`, and `STATUS.md`, and locks calibration via `test_sinusoid_ul95_noncentral_chi2_calibration`. |
| **MINOR-3** (Unscripted `GRIEF.md` diagnostics) | **RESOLVED** | `src/grief_diagnostics.py` and `results/grief_diagnostics.json` now reproduce all extended checks (`clean_spectrum_diagnostics`, `refined_peak` + Venus distance + `nanograv_avg_white_res_chi2`, `four_quarter_coherence`, `joint_reml_gain`, `kernel_robustness` across Matérn-3/2 / Matérn-1/2 / 60-mode power-law GP, and `n=200` parametric GP + whitened-permutation nulls). Every number in `GRIEF.md` matches `results/grief_diagnostics.json`. |
| **MINOR-4** (Conservative same-day TOA suppression) | **RESOLVED** | Explicitly disclosed in `GRIEF.md` §2.2 (`median ls_max_chi2 = 4.43` vs synthetic null `11.39`, strictly conservative on FPR and upper limits). |
| **MINOR-5** (Detector C `fdot` shift + secondary hygiene) | **RESOLVED** | `src/detectors.py:595-607` shifts `freq_at_ref = freq_cpd + fdot_cpd2 * (t_ref_global - t_mean_target)` and is locked by `test_detector_c_chirp_reference_epoch_invariance`; `comb_min2_chi2` evaluation and `controls.py` fixed-GP Detector C validation are disclosed in `GRIEF.md` §2.3–2.4. |

## Test Suite Receipt
- `.venv/bin/pytest -v`: **17 passed in 4.45s** (including both new R2 regression tests).
