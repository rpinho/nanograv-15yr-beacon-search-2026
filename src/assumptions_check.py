"""Executable numerical proofs and concrete counterexamples for ASSUMPTIONS.md."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
from scipy import stats

from .detectors import (
    F_YEAR,
    detector_a_gp_ls_comb,
    detector_c_spatial_veto,
    fit_gp_noise_model,
    gls_sinusoid_batch,
)
from .simulation import (
    generate_red_white_noise,
    generate_synthetic_array,
    generate_uneven_cadence,
    inject_harmonic_comb,
    inject_sinusoid,
)


def run_assumptions_checks(output_path: str = "results/assumptions_verification.json") -> Dict[str, Any]:
    results: Dict[str, Any] = {}

    # 1. Uneven cadence aliasing & seasonal-gap sidelobes (Counterexample)
    rng = np.random.default_rng(1001)
    t_gap = generate_uneven_cadence(rng, n_epochs=150, span_days=4000.0, seasonal_gap_frac=0.25)
    sig = np.full(len(t_gap), 0.3e-6)
    f0 = 0.0123
    y_pure = inject_sinusoid(t_gap, amp=3.0e-6, freq_cpd=f0) + rng.normal(0.0, 0.3e-6, size=len(t_gap))
    gp_gap = fit_gp_noise_model(t_gap, y_pure, sig, fixed_params=(1.0, 1e-9, 1e-9, 500.0))
    c2_main, *_ = gls_sinusoid_batch(gp_gap, np.array([f0]))
    c2_side_p, *_ = gls_sinusoid_batch(gp_gap, np.array([f0 + F_YEAR]))
    c2_side_m, *_ = gls_sinusoid_batch(gp_gap, np.array([f0 - F_YEAR]))
    side_max = float(max(c2_side_p[0], c2_side_m[0]))
    results["A1_cadence_aliasing_sidelobes"] = {
        "main_peak_chi2": float(c2_main[0]),
        "annual_sidelobe_chi2": side_max,
        "sidelobe_to_main_ratio": float(side_max / max(c2_main[0], 1e-12)),
    }

    # 2. Solar-system ephemeris harmonics (1/yr, 2/yr) + off-notch planetary dipole
    rng = np.random.default_rng(1002)
    t_eph = generate_uneven_cadence(rng, n_epochs=140, span_days=4000.0, seasonal_gap_frac=0.10)
    y_n, sig_e = generate_red_white_noise(rng, t_eph, sigma_median=0.4e-6, amp_red=0.3e-6, tau_red=400.0)
    y_eph = y_n + inject_sinusoid(t_eph, amp=2.0e-6, freq_cpd=F_YEAR) + inject_sinusoid(t_eph, amp=1.5e-6, freq_cpd=2.0 * F_YEAR)
    gp_eph = fit_gp_noise_model(t_eph, y_eph, sig_e)
    res_unnotched = detector_a_gp_ls_comb(gp_eph, notch_freqs_cpd=())
    res_notched = detector_a_gp_ls_comb(gp_eph)
    # Off-notch dipole (e.g., Mars/asteroid-belt perturbation at P = 687 days -> f = 0.001455 cpd)
    f_mars = 1.0 / 687.0
    arr_dip = generate_synthetic_array(rng, n_pulsars=24, n_epochs=100, span_days=4000.0, mode="dipole", freq_cpd=f_mars, amp=1.8e-6)
    gps_dip = {p.name: fit_gp_noise_model(p.t_days, p.y, p.sigma, fixed_params=(1.0, 0.05e-6, 0.5e-6, 450.0)) for p in arr_dip}
    sky_dip = {p.name: p.sky_vec for p in arr_dip}
    veto_dip = detector_c_spatial_veto("SYN_00", f_mars, gps_dip, sky_dip)
    results["A2_ephemeris_harmonics_and_dipole"] = {
        "unnotched_annual_chi2": res_unnotched.ls_max_chi2,
        "notched_annual_chi2": res_notched.ls_max_chi2,
        "off_notch_mars_dipole_chi2": veto_dip.dipole_chi2,
        "off_notch_mars_dipole_pval": veto_dip.dipole_pval,
        "off_notch_mars_vetoed": veto_dip.is_vetoed_common_mode,
    }

    # 3. DM-variation red-noise leakage (Kolmogorov-like red noise: white-noise LS vs GP-GLS)
    rng = np.random.default_rng(1003)
    white_fp = 0
    gp_fp = 0
    n_dm_trials = 60
    chi2_thresh_nominal = 20.0
    for _ in range(n_dm_trials):
        t_dm = generate_uneven_cadence(rng, n_epochs=120, span_days=4000.0)
        # Strong red noise mimicking unmodeled DM variations (amp_red = 4 * sigma)
        y_dm, sig_dm = generate_red_white_noise(rng, t_dm, sigma_median=0.4e-6, amp_red=1.6e-6, tau_red=600.0)
        gp_white_only = fit_gp_noise_model(t_dm, y_dm, sig_dm, fixed_params=(1.0, 1e-9, 1e-12, 500.0))
        gp_full = fit_gp_noise_model(t_dm, y_dm, sig_dm)
        r_w = detector_a_gp_ls_comb(gp_white_only)
        r_g = detector_a_gp_ls_comb(gp_full)
        if r_w.ls_max_chi2 > chi2_thresh_nominal:
            white_fp += 1
        if r_g.ls_max_chi2 > chi2_thresh_nominal:
            gp_fp += 1
    results["A3_dm_red_noise_leakage"] = {
        "n_trials": n_dm_trials,
        "threshold_chi2": chi2_thresh_nominal,
        "white_noise_ls_fpr": white_fp / n_dm_trials,
        "gp_gls_fpr": gp_fp / n_dm_trials,
    }

    # 4. Binary orbital harmonics leakage
    rng = np.random.default_rng(1004)
    t_bin = generate_uneven_cadence(rng, n_epochs=150, span_days=4000.0)
    y_nb, sig_b = generate_red_white_noise(rng, t_bin, sigma_median=0.4e-6, amp_red=0.3e-6, tau_red=500.0)
    pb_days = 171.4
    y_bin = y_nb + inject_harmonic_comb(t_bin, amp=2.2e-6, f0_cpd=1.0 / pb_days, n_harmonics=3)
    gp_bin = fit_gp_noise_model(t_bin, y_bin, sig_b)
    r_bin_un = detector_a_gp_ls_comb(gp_bin, binary_pb_days=None)
    r_bin_no = detector_a_gp_ls_comb(gp_bin, binary_pb_days=pb_days)
    results["A4_binary_orbital_harmonics"] = {
        "pb_days": pb_days,
        "unnotched_comb_chi2": r_bin_un.comb_max_chi2,
        "unnotched_comb_min2_chi2": r_bin_un.comb_min2_chi2,
        "notched_comb_chi2": r_bin_no.comb_max_chi2,
        "notched_comb_min2_chi2": r_bin_no.comb_min2_chi2,
    }

    # 5. Naive whitening (LS on L^{-1} y) vs Exact GP-GLS (W y against W X)
    rng = np.random.default_rng(1005)
    t_w = generate_uneven_cadence(rng, n_epochs=150, span_days=4000.0)
    y_nw, sig_w = generate_red_white_noise(rng, t_w, sigma_median=0.3e-6, amp_red=1.5e-6, tau_red=600.0)
    f_low = 0.0012  # period ~833 days, comparable to tau_red=600 days
    y_low = y_nw + inject_sinusoid(t_w, amp=1.8e-6, freq_cpd=f_low)
    params_true = (1.0, 1e-9, 1.5e-6, 600.0)
    gp_w = fit_gp_noise_model(t_w, y_low, sig_w, fixed_params=params_true)
    c2_exact, *_ = gls_sinusoid_batch(gp_w, np.array([f_low]))
    # Naive LS on whitened vector y_white_perp against unwhitened [cos, sin]
    t_c = gp_w.t_centered
    X_naive = np.column_stack([np.ones(len(t_c)), np.cos(2.0 * np.pi * f_low * t_c), np.sin(2.0 * np.pi * f_low * t_c)])
    beta_n, *_ = np.linalg.lstsq(X_naive, gp_w.y_white_perp, rcond=None)
    y_hat_n = X_naive @ beta_n
    c2_naive = float(np.dot(y_hat_n, y_hat_n) - len(t_c) * (np.mean(gp_w.y_white_perp) ** 2))
    results["A5_naive_whitening_vs_exact_gls"] = {
        "freq_cpd": f_low,
        "exact_gp_gls_chi2": float(c2_exact[0]),
        "naive_whitened_ls_chi2": c2_naive,
        "power_loss_ratio": float(c2_naive / max(c2_exact[0], 1e-12)),
    }

    # 6. GP variance-absorption saturation under null-only fitting
    rng = np.random.default_rng(1006)
    t_sat = generate_uneven_cadence(rng, n_epochs=120, span_days=3600.0)
    sig_sat = np.full(len(t_sat), 0.3e-6)
    y_base = rng.normal(0.0, 0.3e-6, size=len(t_sat))
    sat_curve = []
    for snr_a in (1.0, 3.0, 10.0, 30.0):
        amp = snr_a * 0.3e-6
        y_s = y_base + inject_sinusoid(t_sat, amp=amp, freq_cpd=0.0085)
        gp_nullfit = fit_gp_noise_model(t_sat, y_s, sig_sat)
        c2_nf, *_ = gls_sinusoid_batch(gp_nullfit, np.array([0.0085]))
        theo_cap = len(t_sat) * (0.5 * amp * amp) / (0.3e-6 ** 2 + 0.5 * amp * amp)
        sat_curve.append(
            {
                "amp_over_sigma": snr_a,
                "null_fitted_chi2": float(c2_nf[0]),
                "theoretical_saturation_bound": float(theo_cap),
                "fitted_equad_over_sigma": float(gp_nullfit.equad / 0.3e-6),
            }
        )
    results["A6_gp_variance_absorption_saturation"] = sat_curve

    # 7. Look-elsewhere / trials factor inflation
    rng = np.random.default_rng(1007)
    max_chi2s = []
    for _ in range(80):
        t_le = generate_uneven_cadence(rng, n_epochs=130, span_days=4000.0)
        sig_le = np.full(len(t_le), 0.4e-6)
        y_le = rng.normal(0.0, 0.4e-6, size=len(t_le))
        gp_le = fit_gp_noise_model(t_le, y_le, sig_le, fixed_params=(1.0, 1e-9, 1e-12, 500.0))
        r_le = detector_a_gp_ls_comb(gp_le)
        max_chi2s.append(r_le.ls_max_chi2)
    med_max = float(np.median(max_chi2s))
    naive_p = float(stats.chi2.sf(med_max, df=2))
    results["A7_look_elsewhere_trials_factor"] = {
        "n_null_trials": len(max_chi2s),
        "single_trial_chi2_df2_median": float(stats.chi2.ppf(0.5, df=2)),
        "grid_max_median_chi2": med_max,
        "naive_uncorrected_pval_at_median_null": naive_p,
        "empirical_p99_chi2": float(np.quantile(max_chi2s, 0.99)),
    }

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(results, indent=2) + "\n")
    return results


if __name__ == "__main__":
    print(json.dumps(run_assumptions_checks(), indent=2))
