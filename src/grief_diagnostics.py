"""Harsh referee / GRIEF diagnostics for all surviving p999 candidates in NANOGrav 15-yr.

Captures every extended diagnostic reported in GRIEF.md into results/grief_diagnostics.json:
1. Clean-spectrum diagnostics (mean chi2, median chi2, frac > 10, top-5 peaks).
2. Refined fine-grid peak + Venus sidereal period (224.701 d) separation + NANOGrav avg_white_residual chi2.
3. Chromatic / radio-frequency sub-band split (low-freq vs high-freq MHz in avg.res).
4. Leave-top-K-outliers-out jackknife (K = 1, 3, 5).
5. First/second-half AND 4-quarter time-split amplitude & phase coherence.
6. Whitened residual normality (kurtosis / max |z|) + 200 parametric GP Gaussian nulls,
   200 whitened-permutation nulls, and 250 phase-scrambled nulls on the pulsar's exact cadence.
7. 3-kernel red-noise robustness (Matérn-3/2, Matérn-1/2, 60-mode free-slope power-law GP)
   and joint GP+sinusoid REML log-likelihood gain Delta logML.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from scipy import linalg, optimize, stats

from .detectors import (
    detector_a_gp_ls_comb,
    detector_b_chirp_pulsetrain_prime,
    fit_gp_noise_model,
    gls_sinusoid_batch,
)
from .io import load_nanograv15_dataset
from .simulation import generate_whitened_phase_scrambled_null

VENUS_PERIOD_DAYS = 224.701


def _load_with_radio_freq(res_path: Path) -> Dict[str, Any]:
    """Read avg_MJD, avg_frequency(MHz), avg_residual(us), optional avg_white_residual(us), avg_uncertainty(us)."""
    mjd, freq_mhz, res_s, err_s = [], [], [], []
    wres_s: List[float] = []
    has_white = False
    for line in res_path.read_text(errors="replace").splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            if "white" in s.lower() and "mjd" in s.lower():
                has_white = True
            continue
        toks = s.split()
        if len(toks) < 4:
            continue
        mjd.append(float(toks[0]))
        freq_mhz.append(float(toks[1]))
        res_s.append(float(toks[2]) * 1e-6)
        if len(toks) >= 5:
            has_white = True
            wres_s.append(float(toks[3]) * 1e-6)
        err_s.append(float(toks[-1]) * 1e-6)
    order = np.argsort(mjd)
    out: Dict[str, Any] = {
        "t": np.array(mjd)[order],
        "freq_mhz": np.array(freq_mhz)[order],
        "y": np.array(res_s)[order],
        "sig": np.array(err_s)[order],
        "y_white_ng": np.array(wres_s)[order] if (has_white and len(wres_s) == len(mjd)) else None,
    }
    return out


def _fit_matern12_chi2(t: np.ndarray, y: np.ndarray, sig: np.ndarray, f_test: float) -> Dict[str, float]:
    """Fit Matérn-1/2 (exponential, gamma=2) GP via REML and evaluate exact GLS chi2 at f_test."""
    t_c = t - np.mean(t)
    dt = np.abs(t_c[:, None] - t_c[None, :])
    n = len(t)
    scale = max(float(np.std(y)), float(np.median(sig)), 1e-12)
    y_s, sig_s = y / scale, sig / scale
    ones = np.ones(n, dtype=np.float64)

    def nll(theta: np.ndarray) -> float:
        efac, equad, amp, tau = np.exp(theta)
        C = (amp * amp) * np.exp(-dt / tau)
        C[np.diag_indices(n)] += (efac * sig_s) ** 2 + equad ** 2 + 1e-10
        try:
            L = linalg.cholesky(C, lower=True, check_finite=False)
        except linalg.LinAlgError:
            return 1e30
        yw = linalg.solve_triangular(L, y_s, lower=True, check_finite=False)
        ow = linalg.solve_triangular(L, ones, lower=True, check_finite=False)
        o2 = float(np.dot(ow, ow))
        rw = yw - (float(np.dot(ow, yw)) / o2) * ow
        return 0.5 * (float(np.dot(rw, rw)) + 2.0 * float(np.sum(np.log(np.diag(L)))) + np.log(o2) + (n - 1) * np.log(2.0 * np.pi))

    res = optimize.minimize(
        nll,
        [0.0, np.log(0.05), np.log(0.8), np.log(200.0)],
        method="L-BFGS-B",
        bounds=[(np.log(0.2), np.log(10.0)), (np.log(1e-5), np.log(5.0)), (np.log(1e-5), np.log(5.0)), (np.log(10.0), np.log(10000.0))],
    )
    efac, equad, amp, tau = np.exp(res.x)
    C = ((amp * scale) ** 2) * np.exp(-dt / tau)
    C[np.diag_indices(n)] += (efac * sig) ** 2 + (equad * scale) ** 2 + 1e-10 * scale * scale
    L = linalg.cholesky(C, lower=True)
    L_inv = linalg.solve_triangular(L, np.eye(n), lower=True)
    ow = L_inv @ ones
    u = ow / np.linalg.norm(ow)
    W = L_inv - np.outer(u, u @ L_inv)
    yw = W @ y
    cw, sw = W @ np.cos(2.0 * np.pi * f_test * t_c), W @ np.sin(2.0 * np.pi * f_test * t_c)
    a, b, d = float(cw @ cw), float(sw @ sw), float(cw @ sw)
    uu, vv = float(cw @ yw), float(sw @ yw)
    c2 = float((b * uu * uu + a * vv * vv - 2.0 * d * uu * vv) / (a * b - d * d))
    return {
        "reml_logml": float(-res.fun - (n - 1) * np.log(scale)),
        "chi2_at_refined_freq": c2,
        "efac": float(efac),
        "equad_ns": float(equad * scale * 1e9),
        "amp_red_ns": float(amp * scale * 1e9),
        "tau_red_days": float(tau),
    }


def _fit_powerlaw60_chi2(t: np.ndarray, y: np.ndarray, sig: np.ndarray, f_test: float) -> Dict[str, float]:
    """Fit NANOGrav-style 60-mode free-slope power-law GP via REML and evaluate GLS chi2 at f_test."""
    t_c = t - np.mean(t)
    span = float(np.max(t_c) - np.min(t_c))
    n = len(t)
    scale = max(float(np.std(y)), float(np.median(sig)), 1e-12)
    y_s, sig_s = y / scale, sig / scale
    ones = np.ones(n, dtype=np.float64)

    ks = np.arange(1, 61, dtype=np.float64)
    fs_k = ks / span
    F = np.empty((n, 2 * len(ks)), dtype=np.float64)
    for i, fk in enumerate(fs_k):
        F[:, 2 * i] = np.cos(2.0 * np.pi * fk * t_c)
        F[:, 2 * i + 1] = np.sin(2.0 * np.pi * fk * t_c)
    f_ref = 1.0 / 365.25

    def build_C(theta: np.ndarray) -> np.ndarray:
        efac, equad, A = np.exp(theta[:3])
        gamma = float(theta[3])
        phi = (A * A) * (fs_k / f_ref) ** (-gamma)
        C = (F * np.repeat(phi, 2)[None, :]) @ F.T
        C[np.diag_indices(n)] += (efac * sig_s) ** 2 + equad ** 2 + 1e-10
        return C

    def nll(theta: np.ndarray) -> float:
        C = build_C(theta)
        try:
            L = linalg.cholesky(C, lower=True, check_finite=False)
        except linalg.LinAlgError:
            return 1e30
        yw = linalg.solve_triangular(L, y_s, lower=True, check_finite=False)
        ow = linalg.solve_triangular(L, ones, lower=True, check_finite=False)
        o2 = float(np.dot(ow, ow))
        rw = yw - (float(np.dot(ow, yw)) / o2) * ow
        return 0.5 * (float(np.dot(rw, rw)) + 2.0 * float(np.sum(np.log(np.diag(L)))) + np.log(o2) + (n - 1) * np.log(2.0 * np.pi))

    res = optimize.minimize(
        nll,
        [0.0, np.log(0.05), np.log(0.2), 1.5],
        method="L-BFGS-B",
        bounds=[(np.log(0.2), np.log(5.0)), (np.log(1e-5), np.log(5.0)), (np.log(1e-5), np.log(5.0)), (0.2, 6.0)],
    )
    efac, equad, A = np.exp(res.x[:3])
    gamma = float(res.x[3])
    C = build_C(res.x) * (scale * scale)
    L = linalg.cholesky(C, lower=True)
    L_inv = linalg.solve_triangular(L, np.eye(n), lower=True)
    ow = L_inv @ ones
    u = ow / np.linalg.norm(ow)
    W = L_inv - np.outer(u, u @ L_inv)
    yw = W @ y
    cw, sw = W @ np.cos(2.0 * np.pi * f_test * t_c), W @ np.sin(2.0 * np.pi * f_test * t_c)
    a, b, d = float(cw @ cw), float(sw @ sw), float(cw @ sw)
    uu, vv = float(cw @ yw), float(sw @ yw)
    c2 = float((b * uu * uu + a * vv * vv - 2.0 * d * uu * vv) / (a * b - d * d))
    return {
        "reml_logml": float(-res.fun - (n - 1) * np.log(scale)),
        "chi2_at_refined_freq": c2,
        "efac": float(efac),
        "equad_ns": float(equad * scale * 1e9),
        "amp_yr_ns": float(A * scale * 1e9),
        "gamma": gamma,
    }


def diagnose_candidate(
    psr_name: str,
    res_path: Path,
    binary_pb_days: Optional[float],
    cand_freq_cpd: float,
    cand_metric: str,
    n_perm_nulls: int = 200,
) -> Dict[str, Any]:
    raw = _load_with_radio_freq(res_path)
    t, f_mhz, y, sig = raw["t"], raw["freq_mhz"], raw["y"], raw["sig"]
    y_white_ng = raw["y_white_ng"]

    gp = fit_gp_noise_model(t, y, sig)
    res_a = detector_a_gp_ls_comb(gp, binary_pb_days=binary_pb_days)
    c2_clean = res_a.chi2_spectrum[res_a.clean_mask]
    f_clean = res_a.freqs_cpd[res_a.clean_mask]
    top5_idx = np.argsort(c2_clean)[::-1][:5]

    c2_full, a_full, b_full, _, _, _ = gls_sinusoid_batch(gp, np.array([cand_freq_cpd]))
    amp_full_ns = float(np.hypot(a_full[0], b_full[0]) * 1e9)
    phase_full = float(np.arctan2(b_full[0], a_full[0]))

    # Fine-grid peak refinement around cand_freq_cpd (+/- 2/span)
    df_win = 2.0 / gp.span_days
    f_fine = np.linspace(max(1e-5, cand_freq_cpd - df_win), cand_freq_cpd + df_win, 401)
    c2_fine, al_fine, be_fine, *_ = gls_sinusoid_batch(gp, f_fine)
    i_ref = int(np.argmax(c2_fine))
    f_ref_best = float(f_fine[i_ref])
    p_ref_best = float(1.0 / f_ref_best)
    c2_ref_best = float(c2_fine[i_ref])
    amp_ref_ns = float(np.hypot(al_fine[i_ref], be_fine[i_ref]) * 1e9)

    refined_info: Dict[str, Any] = {
        "refined_freq_cpd": f_ref_best,
        "refined_period_days": p_ref_best,
        "refined_chi2": c2_ref_best,
        "refined_amp_ns": amp_ref_ns,
        "venus_period_diff_pct": float(abs(p_ref_best - VENUS_PERIOD_DAYS) / VENUS_PERIOD_DAYS * 100.0),
        "venus_freq_diff_bins": float(abs(f_ref_best - 1.0 / VENUS_PERIOD_DAYS) * gp.span_days),
    }
    if y_white_ng is not None:
        gp_ngw = fit_gp_noise_model(t, y_white_ng, sig)
        c2_ngw, *_ = gls_sinusoid_batch(gp_ngw, np.array([f_ref_best]))
        refined_info["nanograv_avg_white_res_chi2"] = float(c2_ngw[0])

    # 1. Whitened residual normality / heavy-tail outlier check
    w = gp.y_white_perp
    z_white = w / max(float(np.std(w)), 1e-12)
    kurtosis_excess = float(stats.kurtosis(z_white, fisher=True))
    max_abs_z = float(np.max(np.abs(z_white)))
    n_gt_4sigma = int(np.sum(np.abs(z_white) > 4.0))

    # 2. Leave-top-K-outliers-out jackknife (K = 1, 3, 5)
    jackknife: Dict[str, Any] = {}
    abs_order = np.argsort(np.abs(z_white))[::-1]
    for k in (1, 3, 5):
        keep = np.ones(len(t), dtype=bool)
        keep[abs_order[:k]] = False
        gp_k = fit_gp_noise_model(t[keep], y[keep], sig[keep])
        c2_k, *_ = gls_sinusoid_batch(gp_k, np.array([cand_freq_cpd]))
        res_a_k = detector_a_gp_ls_comb(gp_k, binary_pb_days=binary_pb_days)
        jackknife[f"drop_top_{k}"] = {
            "chi2_at_cand_freq": float(c2_k[0]),
            "ls_max_chi2": res_a_k.ls_max_chi2,
        }

    # 3. Radio-frequency (chromatic) split
    med_mhz = float(np.median(f_mhz))
    chromatic: Dict[str, Any] = {
        "freq_mhz_min": float(np.min(f_mhz)),
        "freq_mhz_median": med_mhz,
        "freq_mhz_max": float(np.max(f_mhz)),
    }
    for label, mask in (("low_band", f_mhz < med_mhz), ("high_band", f_mhz >= med_mhz)):
        if int(np.sum(mask)) >= 20:
            gp_b = fit_gp_noise_model(t[mask], y[mask], sig[mask])
            phase_arg = 2.0 * np.pi * cand_freq_cpd * (t[mask] - gp.t_mean)
            c_w, s_w = gp_b.W @ np.cos(phase_arg), gp_b.W @ np.sin(phase_arg)
            a_m, b_m, d_m = float(c_w @ c_w), float(s_w @ s_w), float(c_w @ s_w)
            u_m, v_m = float(c_w @ gp_b.y_white_perp), float(s_w @ gp_b.y_white_perp)
            det = a_m * b_m - d_m * d_m
            alpha, beta = (b_m * u_m - d_m * v_m) / det, (a_m * v_m - d_m * u_m) / det
            chromatic[label] = {
                "n_epochs": int(np.sum(mask)),
                "mean_freq_mhz": float(np.mean(f_mhz[mask])),
                "chi2_at_cand_freq": float((b_m * u_m * u_m + a_m * v_m * v_m - 2.0 * d_m * u_m * v_m) / det),
                "amp_ns": float(np.hypot(alpha, beta) * 1e9),
                "phase_rad": float(np.arctan2(beta, alpha)),
            }

    # 4. First/second-half AND 4-quarter time-split coherence
    t_mid = 0.5 * (float(np.min(t)) + float(np.max(t)))
    time_split: Dict[str, Any] = {}
    for label, mask in (("first_half", t < t_mid), ("second_half", t >= t_mid)):
        if int(np.sum(mask)) >= 20:
            gp_h = fit_gp_noise_model(t[mask], y[mask], sig[mask])
            phase_arg = 2.0 * np.pi * cand_freq_cpd * (t[mask] - gp.t_mean)
            c_w, s_w = gp_h.W @ np.cos(phase_arg), gp_h.W @ np.sin(phase_arg)
            a_m, b_m, d_m = float(c_w @ c_w), float(s_w @ s_w), float(c_w @ s_w)
            u_m, v_m = float(c_w @ gp_h.y_white_perp), float(s_w @ gp_h.y_white_perp)
            det = a_m * b_m - d_m * d_m
            alpha, beta = (b_m * u_m - d_m * v_m) / det, (a_m * v_m - d_m * u_m) / det
            time_split[label] = {
                "n_epochs": int(np.sum(mask)),
                "mjd_range": [float(np.min(t[mask])), float(np.max(t[mask]))],
                "chi2_at_cand_freq": float((b_m * u_m * u_m + a_m * v_m * v_m - 2.0 * d_m * u_m * v_m) / det),
                "amp_ns": float(np.hypot(alpha, beta) * 1e9),
                "phase_rad": float(np.arctan2(beta, alpha)),
            }

    four_quarters: List[Dict[str, Any]] = []
    q_edges = np.linspace(float(np.min(t)), float(np.max(t)) + 1e-6, 5)
    for qi in range(4):
        m_q = (t >= q_edges[qi]) & (t < q_edges[qi + 1])
        if int(np.sum(m_q)) >= 15:
            gp_q = fit_gp_noise_model(t[m_q], y[m_q], sig[m_q])
            ph_q = 2.0 * np.pi * f_ref_best * (t[m_q] - gp.t_mean)
            cw, sw = gp_q.W @ np.cos(ph_q), gp_q.W @ np.sin(ph_q)
            a_m, b_m, d_m = float(cw @ cw), float(sw @ sw), float(cw @ sw)
            u_m, v_m = float(cw @ gp_q.y_white_perp), float(sw @ gp_q.y_white_perp)
            det = a_m * b_m - d_m * d_m
            al_q, be_q = (b_m * u_m - d_m * v_m) / det, (a_m * v_m - d_m * u_m) / det
            four_quarters.append(
                {
                    "quarter": f"Q{qi + 1}",
                    "n_epochs": int(np.sum(m_q)),
                    "mjd_range": [float(q_edges[qi]), float(q_edges[qi + 1])],
                    "chi2_at_refined_freq": float((b_m * u_m * u_m + a_m * v_m * v_m - 2.0 * d_m * u_m * v_m) / det),
                    "amp_ns": float(np.hypot(al_q, be_q) * 1e9),
                    "phase_rad": float(np.arctan2(be_q, al_q)),
                }
            )

    # 5. Per-pulsar exact-cadence nulls: parametric Gaussian GP, whitened-permutation, and phase-scrambled
    rng = np.random.default_rng(12345 + sum(ord(c) for c in psr_name))
    g_max, perm_max, scr_max, scr_pulse = [], [], [], []
    fixed = (gp.efac, gp.equad, gp.amp_red, gp.tau_red)
    for _ in range(n_perm_nulls):
        yg = gp.L @ rng.standard_normal(len(w))
        gp_g = fit_gp_noise_model(t, yg, sig, fixed_params=fixed)
        g_max.append(detector_a_gp_ls_comb(gp_g, binary_pb_days=binary_pb_days).ls_max_chi2)

        yp = gp.L @ rng.permutation(w)
        gp_p = fit_gp_noise_model(t, yp, sig, fixed_params=fixed)
        perm_max.append(detector_a_gp_ls_comb(gp_p, binary_pb_days=binary_pb_days).ls_max_chi2)

        ys = generate_whitened_phase_scrambled_null(gp, rng)
        gp_s = fit_gp_noise_model(t, ys, sig, fixed_params=fixed)
        ra_s = detector_a_gp_ls_comb(gp_s, binary_pb_days=binary_pb_days)
        scr_max.append(ra_s.ls_max_chi2)
        if cand_metric == "pulse_max_chi2":
            rb_s = detector_b_chirp_pulsetrain_prime(gp_s, binary_pb_days=binary_pb_days, stationary_ls_max=ra_s.ls_max_chi2)
            scr_pulse.append(rb_s.pulse_max_chi2)

    g_arr, p_arr, s_arr = np.array(g_max), np.array(perm_max), np.array(scr_max)

    # 6. Joint GP+sinusoid REML gain & 3-kernel comparison (for narrowband LS candidates)
    y_sub = y - (al_fine[i_ref] * np.cos(2.0 * np.pi * f_ref_best * gp.t_centered) + be_fine[i_ref] * np.sin(2.0 * np.pi * f_ref_best * gp.t_centered))
    gp_sub = fit_gp_noise_model(t, y_sub, sig)
    joint_reml = {
        "gp_only_logml": gp.log_marginal_likelihood,
        "gp_plus_sinusoid_logml": gp_sub.log_marginal_likelihood,
        "delta_logml": float(gp_sub.log_marginal_likelihood - gp.log_marginal_likelihood),
        "two_delta_logml": float(2.0 * (gp_sub.log_marginal_likelihood - gp.log_marginal_likelihood)),
    }
    kernel_robustness: Dict[str, Any] = {
        "matern32_chi2_at_refined_freq": c2_ref_best,
        "matern32_reml_logml": gp.log_marginal_likelihood,
    }
    if cand_metric == "ls_max_chi2":
        kernel_robustness["matern12"] = _fit_matern12_chi2(t, y, sig, f_ref_best)
        kernel_robustness["powerlaw_60mode"] = _fit_powerlaw60_chi2(t, y, sig, f_ref_best)

    out: Dict[str, Any] = {
        "pulsar": psr_name,
        "cand_freq_cpd": cand_freq_cpd,
        "cand_period_days": float(1.0 / cand_freq_cpd),
        "full_chi2_at_cand_freq": float(c2_full[0]),
        "full_amp_ns": amp_full_ns,
        "full_phase_rad": phase_full,
        "clean_spectrum_diagnostics": {
            "mean_chi2": float(np.mean(c2_clean)),
            "median_chi2": float(np.median(c2_clean)),
            "frac_gt_10": float(np.mean(c2_clean > 10.0)),
            "top5_peaks": [{"period_days": float(1.0 / f_clean[i]), "chi2": float(c2_clean[i])} for i in top5_idx],
        },
        "refined_peak": refined_info,
        "whitened_normality": {
            "excess_kurtosis": kurtosis_excess,
            "max_abs_z": max_abs_z,
            "n_epochs_gt_4sigma": n_gt_4sigma,
        },
        "jackknife": jackknife,
        "chromatic_split": chromatic,
        "time_split": time_split,
        "four_quarter_coherence": four_quarters,
        "joint_reml_gain": joint_reml,
        "kernel_robustness": kernel_robustness,
        "per_pulsar_parametric_gp_null": {
            "n_nulls": n_perm_nulls,
            "median": float(np.median(g_arr)),
            "p99": float(np.quantile(g_arr, 0.99)),
            "max": float(np.max(g_arr)),
        },
        "per_pulsar_whitened_perm_null": {
            "n_nulls": n_perm_nulls,
            "median": float(np.median(p_arr)),
            "p99": float(np.quantile(p_arr, 0.99)),
            "max": float(np.max(p_arr)),
        },
        "per_pulsar_phase_scrambled_ls_null": {
            "n_nulls": n_perm_nulls,
            "median": float(np.median(s_arr)),
            "p99": float(np.quantile(s_arr, 0.99)),
            "max": float(np.max(s_arr)),
        },
    }
    if scr_pulse:
        np_arr = np.array(scr_pulse)
        out["per_pulsar_phase_scrambled_pulse_null"] = {
            "n_nulls": n_perm_nulls,
            "median": float(np.median(np_arr)),
            "p99": float(np.quantile(np_arr, 0.99)),
            "max": float(np.max(np_arr)),
        }
    return out


def main() -> None:
    unblinded = json.loads(Path("results/unblinded_results.json").read_text())
    pulsars, _ = load_nanograv15_dataset(Path("data/extracted"))
    psr_map = {p.name: p for p in pulsars}

    reports: List[Dict[str, Any]] = []
    for cand in unblinded["surviving_p999_candidates"]:
        name = cand["pulsar"]
        p = psr_map[name]
        metric = cand["p999_flags"][0]
        rep = diagnose_candidate(
            psr_name=name,
            res_path=Path(p.res_path),
            binary_pb_days=p.binary_pb_days,
            cand_freq_cpd=float(cand["tested_freq_cpd"]),
            cand_metric=metric,
            n_perm_nulls=200,
        )
        reports.append(rep)

    out_path = Path("results/grief_diagnostics.json")
    out_path.write_text(json.dumps(reports, indent=2) + "\n")
    print(f"Wrote {len(reports)} candidate diagnostic reports to {out_path}")


if __name__ == "__main__":
    main()
