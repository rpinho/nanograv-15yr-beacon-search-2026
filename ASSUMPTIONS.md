# ASSUMPTIONS.md — Implicit Assumptions, Mathematical Proofs, and Concrete Counterexamples

Every implicit assumption in our blind search for artificial narrowband, harmonic-comb, chirp, pulse-train, and prime-interval modulations in NANOGrav 15-year pulsar timing residuals is listed below with either a mathematical/numerical proof or a concrete counterexample reproducible via `.venv/bin/python -m src.assumptions_check` (outputs saved to `results/assumptions_verification.json`).

---

## Assumption 1: Uneven Cadence Aliasing & Seasonal-Gap Sidelobes
- **Implicit Assumption**: A single coherent narrowband signal at frequency $f_0$ produces a single isolated spectral peak at $f_0$ without leaking significant power to other frequencies.
- **Verdict**: **FALSE — Concrete Counterexample.**
- **Counterexample (`A1_cadence_aliasing_sidelobes`)**: On a 150-epoch, 4,000-day uneven cadence with a 25% annual solar-conjunction observing gap, a pure sinusoid at $f_0 = 0.0123\,\text{cpd}$ with main-peak $\Delta\chi^2 = 7008.25$ generates annual window-function sidelobes at $f_0 \pm 1/\text{yr}$ of $\Delta\chi^2 = 836.78$ (**11.94% of the main-peak power**).
- **Mitigation**: Any candidate frequency $f^*$ must be checked for window-function sidelobes at $f^* \pm k/\text{yr}$; in our Harmonic-Comb detector, `comb_min2_chi2` requires power at exact integer multiples $2f_0, 3f_0$ (not $f_0 \pm 1/\text{yr}$).

---

## Assumption 2: Solar-System Ephemeris Harmonics & Planetary Dipole Leakage
- **Implicit Assumption**: Solar-system ephemeris errors are confined strictly to $1/\text{yr}$ and do not affect other frequencies or single-pulsar searches.
- **Verdict**: **FALSE — Concrete Counterexample + Veto Proof.**
- **Counterexample (`A2_ephemeris_harmonics_and_dipole`)**:
  1. Unnotched annual + semiannual ephemeris residuals ($1/\text{yr}$ and $2/\text{yr}$) produce $\Delta\chi^2 = 89.49$ in Detector A. Our notch mask at $\{1, 2, 3, 4\}\,\text{yr}^{-1}$ ($\pm 2/T$) suppresses this to $\Delta\chi^2 = 16.22$ (null noise floor).
  2. Off-notch planetary ephemeris errors (e.g., Mars orbital period $P = 687\,\text{d}$, $f = 0.001456\,\text{cpd}$) escape the annual notch mask, **but** produce a coherent spatial dipole $\mathbf{d}\cdot\hat{n}_j$ across the pulsar array. In a 24-pulsar synthetic array, Detector C detects this off-notch dipole with `dipole_chi2 = 7241.12` ($p < 10^{-300}$) and vetoes it (`off_notch_mars_vetoed = True`).
- **Mitigation**: Dual defense — frequency notch mask at $\{1, 2, 3, 4\}\,\text{yr}^{-1}$ PLUS Detector C spatial-dipole veto at any candidate frequency $f^*$.

---

## Assumption 3: Interstellar Medium DM-Variation Leakage
- **Implicit Assumption**: Post-fit narrowband residuals with `DMX` have zero residual dispersion-measure (DM) variation leakage, so white-noise periodograms are well-calibrated.
- **Verdict**: **FALSE — Concrete Counterexample.**
- **Counterexample (`A3_dm_red_noise_leakage`)**: Unmodeled or partially modeled DM variations follow a steep red-noise spectrum (Kolmogorov $\gamma = 8/3$). Across 60 synthetic pulsars with strong red noise ($A_{\text{red}} = 4\sigma$, $\tau_{\text{red}} = 600\,\text{d}$), a naive white-noise Lomb-Scargle detector exceeds $\Delta\chi^2 > 20$ on **60/60 trials (100.0% FPR)**, whereas our GP-whitened GLS Detector A achieves **0/60 (0.0% FPR)** on the exact same residuals.
- **Limitation / Mandatory Follow-up**: Epoch-averaged narrowband residuals combine radio observing bands ($\sim 430\,\text{MHz}$ to $2.1\,\text{GHz}$). An achromatic technosignature (e.g., pulsar spin/orbit modulation) must have equal amplitude across radio frequencies, whereas residual DM leakage scales as $\nu^{-2}$. Any candidate surviving Detectors A/B/C MUST be checked for chromatic $\nu^{-2}$ dependence in sub-band TOAs before claiming an anomaly (disclosed in `GRIEF.md`).

---

## Assumption 4: Binary Pulsar Orbital Harmonics
- **Implicit Assumption**: Timing-model fits (`PB`, `A1`, `T0`, `ECC`, `OM`) remove all binary orbital power from post-fit residuals.
- **Verdict**: **FALSE — Concrete Counterexample.**
- **Counterexample (`A4_binary_orbital_harmonics`)**: Unmodeled orbital eccentricity, Shapiro delay residuals, or orbital period evolution leak power at $k/P_b$ ($k=1,2,3$). For a synthetic binary with $P_b = 171.4\,\text{d}$ and residual harmonic power, unnotched Detector A yields `comb_chi2 = 38.93`, whereas per-pulsar binary notching at $k/P_b$ ($k=1\dots 5$, $\pm 2/T$) suppresses it to `comb_chi2 = 13.48`.
- **Mitigation**: Extract `PB` from each pulsar's `.par` file and dynamically notch $k/P_b$ ($k=1\dots 5$) for every binary pulsar whose orbital frequency falls in our search band.

---

## Assumption 5: Equivalence of Naive Whitening ($L^{-1}y$) and Exact GP-GLS ($W y$ vs $W X$)
- **Implicit Assumption**: Computing standard Lomb-Scargle on Cholesky-whitened residuals $w = L^{-1} y$ is equivalent to exact correlated-noise Generalized Least Squares (GLS).
- **Verdict**: **FALSE — Mathematical Proof & Numerical Counterexample.**
- **Proof**: Under $y = X\beta + \epsilon$, $\epsilon \sim \mathcal{N}(0, C)$ with $C = L L^T$, the exact log-likelihood ratio is $\Delta\chi^2 = y^T C^{-1} X (X^T C^{-1} X)^{-1} X^T C^{-1} y = (L^{-1}y)^T (L^{-1}X) [(L^{-1}X)^T (L^{-1}X)]^{-1} (L^{-1}X)^T (L^{-1}y)$. Projecting $L^{-1}y$ onto the *unwhitened* basis $X$ instead of $L^{-1}X$ is misspecified whenever $L^{-1}$ is non-diagonal (red noise).
- **Counterexample (`A5_naive_whitening_vs_exact_gls`)**: For a sinusoid at $f = 0.0012\,\text{cpd}$ ($P = 833\,\text{d}$) in $\tau_{\text{red}} = 600\,\text{d}$ red noise, exact GP-GLS yields $\Delta\chi^2 = 124.81$, whereas naive whitened LS yields $\Delta\chi^2 = 100.70$ (**19.3% power loss**).
- **Mitigation**: All three detectors (A, B, and C) exclusively use exact GP-GLS projection $W = P_\perp L^{-1}$ applied to *both* data $y$ and templates $X$, verified to $< 10^{-8}$ relative error against the explicit $C^{-1}$ matrix formula in `tests/test_detectors.py`.

---

## Assumption 6: Unbounded Linear Scaling of $\Delta\chi^2$ Under Null-Only GP Fitting
- **Implicit Assumption**: When GP noise parameters $(\text{EFAC}, \text{EQUAD}, A_{\text{red}}, \tau_{\text{red}})$ are fitted to $y$ without a signal term, $\Delta\chi^2$ grows linearly with $A^2/\sigma^2$ without bound.
- **Verdict**: **FALSE — Mathematical Proof & Numerical Verification.**
- **Proof**: Under null-only fitting in the presence of a sinusoid of amplitude $A$ (RMS $A/\sqrt{2}$), the GP marginal likelihood inflates $\text{EQUAD}$ to absorb the signal's excess variance: $\hat{\sigma}_{\text{eff}}^2 \approx \sigma^2 + A^2/2$. Consequently, the GLS statistic saturates at:
  $$\Delta\chi^2_{\text{null-fit}} \approx \frac{N A^2 / 2}{\sigma^2 + A^2 / 2} < N$$
- **Numerical Verification (`A6_gp_variance_absorption_saturation`, $N=120$)**:
  - $A/\sigma = 1$: observed $\Delta\chi^2 = 37.30$ vs theoretical bound $40.00$ ($\text{EQUAD}/\sigma = 0.16$)
  - $A/\sigma = 3$: observed $\Delta\chi^2 = 97.40$ vs theoretical bound $98.18$ ($\text{EQUAD}/\sigma = 1.82$)
  - $A/\sigma = 10$: observed $\Delta\chi^2 = 116.69$ vs theoretical bound $117.65$ ($\text{EQUAD}/\sigma = 6.89$)
  - $A/\sigma = 30$: observed $\Delta\chi^2 = 118.75$ vs theoretical bound $119.73$ ($\text{EQUAD}/\sigma = 20.80 \approx 30/\sqrt{2}$)
- **Consequence**: Null-only GP fitting is **strictly conservative** — it never inflates false positives, still easily clears detection thresholds ($\Delta\chi^2 \sim 37\text{--}119 \gg \text{null p99} \approx 20$), and for any surviving candidate we refit GP + signal jointly to obtain unbiased amplitude estimates.

---

## Assumption 7: Analytical Single-Trial $\chi^2$ p-Values Apply to Grid Maxima
- **Implicit Assumption**: Evaluating $p = P(\chi^2_2 > \max_f \Delta\chi^2(f))$ yields calibrated false-positive rates.
- **Verdict**: **FALSE — Concrete Counterexample.**
- **Counterexample (`A7_look_elsewhere_trials_factor`)**: Across 80 pure white-noise realizations searched over our standard frequency grid, the single-trial $\chi^2_2$ median is `1.386`, but the grid-maximum median is `11.249` (which a naive uncorrected $\chi^2_2$ test falsely reports as $p = 0.0036$ on a *typical* noise realization!), and the empirical 99th percentile is `18.01`.
- **Mitigation**: We NEVER use uncorrected analytical $\chi^2$ p-values for detection decisions. All detection thresholds are calibrated empirically from $\ge 2,000$ phase-scrambled / time-shuffled nulls, and array-wide discovery claims require clearing a Bonferroni-adjusted threshold across all $N_{\text{psr}}$ pulsars ($p_{\text{emp}} < 0.01 / N_{\text{psr}}$ or exceeding the empirical 99.9% single-pulsar threshold AND surviving Detector C spatial veto).

---

## Assumption 8: Single-TOA Outlier Robustness in Sparse Templates (Pulse-Train & Prime-Interval)
- **Implicit Assumption**: Narrow-duty-cycle pulse-train and sparse prime-interval templates test multi-epoch periodicity/aperiodicity.
- **Verdict**: **FALSE without explicit leverage guards — Concrete Counterexample.**
- **Counterexample**: Without an explicit per-epoch energy cap, a single corrupted $20\sigma$ TOA aligns with a narrow template that hits only 1–2 epochs, producing $\Delta\chi^2 \approx 400$ from a single bad data point.
- **Mitigation**: Enforced in code (`min_pulse_hits >= 5`, `prime_covered >= 6`, and `max_single_point_share <= 0.25`) and locked by permanent regression test `test_detector_b_outlier_guard_prevents_single_toa_explosion` in `tests/test_detectors.py`.
