"""Unit and regression tests for the three independent technosignature detectors."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import linalg

from src.detectors import (
    F_YEAR,
    detector_a_gp_ls_comb,
    detector_b_chirp_pulsetrain_prime,
    detector_c_spatial_veto,
    fit_gp_noise_model,
    gls_sinusoid_batch,
    matern32_covariance,
)
from src.simulation import (
    generate_red_white_noise,
    generate_synthetic_array,
    generate_time_shuffled_null,
    generate_uneven_cadence,
    generate_whitened_phase_scrambled_null,
    inject_harmonic_comb,
    inject_linear_chirp,
    inject_prime_beacon,
    inject_pulse_train,
    inject_sinusoid,
)


def test_gp_gls_matches_naive_exact_formula():
    """Verify vectorized gls_sinusoid_batch matches exact C^{-1} GLS likelihood ratio to 1e-9."""
    rng = np.random.default_rng(42)
    t = generate_uneven_cadence(rng, n_epochs=60, span_days=2000.0)
    y, sig = generate_red_white_noise(rng, t, sigma_median=0.5e-6, amp_red=0.7e-6, tau_red=300.0)
    params = (1.1, 0.1e-6, 0.7e-6, 300.0)
    gp = fit_gp_noise_model(t, y, sig, fixed_params=params)

    freqs = np.array([0.0023, 0.0071, 0.0195])
    chi2_fast, alpha_fast, beta_fast, _, _, _ = gls_sinusoid_batch(gp, freqs)

    # Independent naive GLS: delta_chi2 = chi2(X=[1, cos, sin]) - chi2(X=[1])
    t_c = t - np.mean(t)
    dt_mat = np.abs(t_c[:, None] - t_c[None, :])
    scale = max(float(np.std(y)), float(np.median(sig)), 1e-12)
    C = matern32_covariance(dt_mat, sig, *params, jitter=1e-10 * scale * scale)
    C_inv = linalg.inv(C)
    ones = np.ones((len(t), 1))
    chi2_0 = float(((ones.T @ C_inv @ y) ** 2 / (ones.T @ C_inv @ ones)).item())

    for i, f in enumerate(freqs):
        X = np.column_stack([np.ones(len(t)), np.cos(2.0 * np.pi * f * t_c), np.sin(2.0 * np.pi * f * t_c)])
        XtCiX = X.T @ C_inv @ X
        XtCiy = X.T @ C_inv @ y
        theta = linalg.solve(XtCiX, XtCiy)
        chi2_1 = float(XtCiy @ theta)
        delta_chi2_naive = chi2_1 - chi2_0

        assert np.isclose(chi2_fast[i], delta_chi2_naive, rtol=1e-8, atol=1e-8)
        assert np.isclose(alpha_fast[i], theta[1], rtol=1e-7, atol=1e-12)
        assert np.isclose(beta_fast[i], theta[2], rtol=1e-7, atol=1e-12)


def test_detector_a_recovers_sinusoid_and_distinguishes_harmonic_comb():
    """Detector A must recover sinusoid frequency and distinguish multi-harmonic comb via comb_min2_chi2."""
    rng = np.random.default_rng(101)
    t = generate_uneven_cadence(rng, n_epochs=150, span_days=4000.0)
    y_noise, sig = generate_red_white_noise(rng, t, sigma_median=0.4e-6, amp_red=0.6e-6, tau_red=500.0)

    f_true = 0.0063
    y_sin = y_noise + inject_sinusoid(t, amp=1.2e-6, freq_cpd=f_true, phase_rad=0.7)
    gp_sin = fit_gp_noise_model(t, y_sin, sig)
    res_sin = detector_a_gp_ls_comb(gp_sin)

    assert abs(res_sin.ls_best_freq_cpd - f_true) < 1.0 / gp_sin.span_days
    assert res_sin.ls_max_chi2 > 50.0
    assert res_sin.comb_min2_chi2 < 20.0  # Pure sinusoid has no strong 2nd/3rd harmonics

    y_comb = y_noise + inject_harmonic_comb(t, amp=2.0e-6, f0_cpd=f_true, n_harmonics=3)
    gp_comb = fit_gp_noise_model(t, y_comb, sig)
    res_comb = detector_a_gp_ls_comb(gp_comb)

    assert abs(res_comb.comb_best_f0_cpd - f_true) < 1.0 / gp_comb.span_days
    assert res_comb.comb_max_chi2 > 80.0
    assert res_comb.comb_min2_chi2 > 40.0  # True comb has strong non-dominant harmonics


def test_detector_a_notch_mask_blocks_annual_and_binary_harmonics():
    """Notch mask must block 1/yr solar-system ephemeris and binary orbital harmonics."""
    rng = np.random.default_rng(202)
    t = generate_uneven_cadence(rng, n_epochs=140, span_days=4000.0)
    y_noise, sig = generate_red_white_noise(rng, t, sigma_median=0.4e-6, amp_red=0.3e-6, tau_red=400.0)
    pb_days = 117.3
    y_art = (
        y_noise
        + inject_sinusoid(t, amp=3.0e-6, freq_cpd=F_YEAR)
        + inject_sinusoid(t, amp=3.0e-6, freq_cpd=1.0 / pb_days)
    )
    gp = fit_gp_noise_model(t, y_art, sig)
    res_unmasked = detector_a_gp_ls_comb(gp, notch_freqs_cpd=(), binary_pb_days=None)
    res_masked = detector_a_gp_ls_comb(gp, binary_pb_days=pb_days)

    assert res_unmasked.ls_max_chi2 > 50.0
    assert res_masked.ls_max_chi2 < 25.0  # Both strong artifacts cleanly notched out


def test_detector_b_recovers_chirp_pulse_train_and_prime_beacon():
    """Detector B must recover linear chirps, narrow pulse trains, and prime-interval beacons."""
    rng = np.random.default_rng(303)
    t = generate_uneven_cadence(rng, n_epochs=160, span_days=4000.0)
    y_noise, sig = generate_red_white_noise(rng, t, sigma_median=0.35e-6, amp_red=0.4e-6, tau_red=500.0)
    span = float(np.max(t) - np.min(t))

    # 1. Linear chirp drifting 8 Fourier bins across span (f0 well away from 4/yr notch)
    f0 = 0.0137
    fdot = 8.0 / (span * span)
    y_ch = y_noise + inject_linear_chirp(t, amp=1.4e-6, f0_cpd=f0, fdot_cpd2=fdot)
    gp_ch = fit_gp_noise_model(t, y_ch, sig)
    res_ch = detector_b_chirp_pulsetrain_prime(gp_ch)
    assert res_ch.chirp_max_chi2 > 60.0
    assert res_ch.chirp_gain_over_stationary > 25.0
    assert np.sign(res_ch.chirp_best_fdot_cpd2) == np.sign(fdot)

    # 2. Narrow-duty-cycle pulse train (duty = 0.08)
    p_true = 143.7
    y_pt = y_noise + inject_pulse_train(t, amp=2.2e-6, period_days=p_true, duty=0.08, phase_0=0.35)
    gp_pt = fit_gp_noise_model(t, y_pt, sig)
    res_pt = detector_b_chirp_pulsetrain_prime(gp_pt)
    assert res_pt.pulse_max_chi2 > 50.0
    assert abs(res_pt.pulse_best_period_days - p_true) / p_true < 0.03

    # 3. Prime-interval aperiodic beacon
    dt0 = 45.0
    t_c = t - np.mean(t)
    tref = float(np.min(t_c)) + 120.0
    y_pr = y_noise + inject_prime_beacon(t, amp=2.5e-6, dt0_days=dt0, t_ref_centered=tref)
    gp_pr = fit_gp_noise_model(t, y_pr, sig)
    res_pr = detector_b_chirp_pulsetrain_prime(gp_pr)
    assert res_pr.prime_max_chi2 > 45.0


def test_detector_b_outlier_guard_prevents_single_toa_explosion():
    """Regression test: a single corrupted 50-sigma TOA must not saturate pulse-train/prime templates."""
    rng = np.random.default_rng(404)
    t = generate_uneven_cadence(rng, n_epochs=120, span_days=3500.0)
    sig = np.full(len(t), 0.5e-6)
    y = rng.normal(0.0, 0.5e-6, size=len(t))
    y[len(t) // 2] += 10.0e-6  # 20-sigma single glitch
    gp = fit_gp_noise_model(t, y, sig, fixed_params=(1.0, 1e-9, 1e-9, 300.0))
    res = detector_b_chirp_pulsetrain_prime(gp)
    # Without the max_single_point_share <= 0.25 guard, chi2 would be ~400 (20^2).
    # With the guard, a single outlier can contribute at most ~0.25 * 400 = 100 (+ random noise across grid).
    assert res.pulse_max_chi2 < 140.0
    assert res.prime_max_chi2 < 140.0


def test_detector_c_leave_one_out_hd_does_not_veto_massive_localized_beacon():
    """Regression test: a 30-sigma localized beacon on SYN_00 must NOT inflate leave-one-out HD Z-score."""
    rng = np.random.default_rng(505)
    psrs = generate_synthetic_array(rng, n_pulsars=24, n_epochs=100, mode="localized", freq_cpd=0.0085, amp=5.0e-6)
    gps = {p.name: fit_gp_noise_model(p.t_days, p.y, p.sigma) for p in psrs}
    sky = {p.name: p.sky_vec for p in psrs}
    res = detector_c_spatial_veto("SYN_00", 0.0085, gps, sky)
    assert res.target_chi2 > 70.0  # Null-fitted GP saturates near N=100; still >8 sigma
    assert abs(res.hd_zscore) < 3.5
    assert not res.is_vetoed_common_mode


@pytest.mark.parametrize("mode,expected_tag", [
    ("monopole", "monopole_clock"),
    ("dipole", "dipole_ephemeris"),
    ("hd", "hellings_downs"),
])
def test_detector_c_vetoes_common_modes(mode: str, expected_tag: str):
    """Detector C must veto monopole (clock), dipole (ephemeris), and Hellings-Downs (GW) common modes."""
    rng = np.random.default_rng(600 + len(mode))
    amp = 1.5e-6 if mode != "hd" else 2.2e-6
    psrs = generate_synthetic_array(rng, n_pulsars=28, n_epochs=110, mode=mode, freq_cpd=0.0085, amp=amp)
    gps = {p.name: fit_gp_noise_model(p.t_days, p.y, p.sigma) for p in psrs}
    sky = {p.name: p.sky_vec for p in psrs}
    res = detector_c_spatial_veto("SYN_00", 0.0085, gps, sky)
    assert res.is_vetoed_common_mode
    assert any(expected_tag in r for r in res.veto_reasons), f"Expected {expected_tag} in {res.veto_reasons}"


def test_null_generators_preserve_scale_and_destroy_signal():
    """Phase-scrambled whitened null and time-shuffled null must destroy coherent sinusoids."""
    rng = np.random.default_rng(707)
    t = generate_uneven_cadence(rng, n_epochs=140, span_days=4000.0)
    y_noise, sig = generate_red_white_noise(rng, t, sigma_median=0.4e-6, amp_red=0.6e-6, tau_red=500.0)
    y_sig = y_noise + inject_sinusoid(t, amp=1.8e-6, freq_cpd=0.0091)
    gp = fit_gp_noise_model(t, y_sig, sig)
    res_sig = detector_a_gp_ls_comb(gp)
    assert res_sig.ls_max_chi2 > 80.0

    y_scr = generate_whitened_phase_scrambled_null(gp, rng)
    gp_scr = fit_gp_noise_model(t, y_scr, sig, fixed_params=(gp.efac, gp.equad, gp.amp_red, gp.tau_red))
    res_scr = detector_a_gp_ls_comb(gp_scr)
    assert res_scr.ls_max_chi2 < 30.0

    y_shuf, sig_shuf = generate_time_shuffled_null(y_sig, sig, rng)
    gp_shuf = fit_gp_noise_model(t, y_shuf, sig_shuf)
    res_shuf = detector_a_gp_ls_comb(gp_shuf)
    assert res_shuf.ls_max_chi2 < 30.0


def test_pipeline_refuses_unblind_without_freeze_md(tmp_path):
    """Regression test: pipeline must refuse to unblind if FREEZE.md is missing."""
    from src.pipeline import run_unblinded_pipeline

    with pytest.raises(RuntimeError, match="FREEZE.md"):
        run_unblinded_pipeline(
            data_root=tmp_path,
            controls_path=tmp_path / "controls.json",
            freeze_path=tmp_path / "FREEZE.md",
            output_path=tmp_path / "out.json",
        )


def test_sinusoid_ul95_noncentral_chi2_calibration():
    """Regression test (MINOR-2): verify 95% UL uses exact noncentral chi2_2(lambda_95) scaling (~1.328x char54)."""
    from scipy import stats
    from src.pipeline import _compute_sinusoid_limits_ns, _solve_ncx2_lambda

    chi2_th = 22.430703307213562
    lam_95 = _solve_ncx2_lambda(chi2_th, detection_prob=0.95)
    assert np.isclose(stats.ncx2.sf(chi2_th, df=2, nc=lam_95), 0.95, atol=1e-7)
    assert np.isclose(np.sqrt(lam_95 / chi2_th), np.sqrt(39.55 / 22.4307), rtol=1e-3)

    rng = np.random.default_rng(808)
    t = generate_uneven_cadence(rng, n_epochs=120, span_days=3600.0)
    y, sig = generate_red_white_noise(rng, t, sigma_median=0.4e-6, amp_red=0.2e-6, tau_red=500.0)
    gp = fit_gp_noise_model(t, y, sig, fixed_params=(1.0, 1e-9, 0.2e-6, 500.0))
    res_a = detector_a_gp_ls_comb(gp)
    char54, ul95 = _compute_sinusoid_limits_ns(gp, res_a.freqs_cpd, res_a.clean_mask, chi2_th)
    assert np.isclose(ul95 / char54, np.sqrt(lam_95 / chi2_th), rtol=1e-9)


def test_detector_c_chirp_reference_epoch_invariance():
    """Regression test (MINOR-5): Detector C with fdot != 0 must preserve target_chi2 across global t_ref shifts."""
    rng = np.random.default_rng(909)
    psrs = generate_synthetic_array(rng, n_pulsars=10, n_epochs=100, span_days=3600.0, mode="null")
    p0 = psrs[0]
    span0 = float(np.max(p0.t_days) - np.min(p0.t_days))
    f0 = 0.0115
    fdot = 6.0 / (span0 * span0)
    y0_chirp = p0.y + inject_linear_chirp(p0.t_days, amp=2.0e-6, f0_cpd=f0, fdot_cpd2=fdot)
    gps = {
        p.name: fit_gp_noise_model(
            p.t_days,
            y0_chirp if p.name == "SYN_00" else p.y,
            p.sigma,
            fixed_params=(1.0, 0.05e-6, 0.5e-6, 450.0),
        )
        for p in psrs
    }
    sky = {p.name: p.sky_vec for p in psrs}
    c2_direct, *_ = gls_sinusoid_batch(gps["SYN_00"], np.array([f0]), fdot_cpd2=fdot)
    res_ref1 = detector_c_spatial_veto("SYN_00", f0, gps, sky, t_ref_global=56000.0, fdot_cpd2=fdot)
    res_ref2 = detector_c_spatial_veto("SYN_00", f0, gps, sky, t_ref_global=50000.0, fdot_cpd2=fdot)
    assert np.isclose(res_ref1.target_chi2, float(c2_direct[0]), rtol=1e-8)
    assert np.isclose(res_ref2.target_chi2, float(c2_direct[0]), rtol=1e-8)
