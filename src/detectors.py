"""Three genuinely independent technosignature modulation detectors for pulsar timing residuals.

Detector A: GP red-noise-whitened GLS Lomb-Scargle + Harmonic-Comb detector.
Detector B: Matched-filter linear chirp + narrow-duty-cycle pulse-train + prime-interval beacon detector.
Detector C: Cross-pulsar spatial-correlation veto (Monopole/Clock, Dipole/Ephemeris, Hellings-Downs/GW).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import linalg, optimize, stats


PRIMES_12 = np.array(
    [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37],
    dtype=np.float64,
)

# Solar-system / Earth-orbit / observing-cadence frequencies (cycles / day)
F_YEAR = 1.0 / 365.25
DEFAULT_NOTCH_FREQS_CPD = (
    F_YEAR,
    2.0 * F_YEAR,
    3.0 * F_YEAR,
    4.0 * F_YEAR,
)


@dataclass(frozen=True)
class GPNoiseModel:
    """Fitted Gaussian Process red+white noise model and precomputed whitening operators."""

    efac: float
    equad: float
    amp_red: float
    tau_red: float
    log_marginal_likelihood: float
    L: np.ndarray  # Lower Cholesky factor of covariance C = L L^T
    W: np.ndarray  # Whitening + mean-projection operator P_perp L^{-1}
    y_white_perp: np.ndarray  # W @ y
    t_centered: np.ndarray  # t - t_mean (days)
    t_mean: float
    span_days: float


@dataclass(frozen=True)
class DetectorAResult:
    """Output of Detector A (GP-GLS Lomb-Scargle + Harmonic Comb)."""

    ls_max_chi2: float
    ls_best_freq_cpd: float
    ls_best_amp: Tuple[float, float]
    comb_max_chi2: float
    comb_min2_chi2: float
    comb_best_f0_cpd: float
    n_clean_freqs: int
    freqs_cpd: np.ndarray
    chi2_spectrum: np.ndarray
    clean_mask: np.ndarray


@dataclass(frozen=True)
class DetectorBResult:
    """Output of Detector B (Chirp + Pulse-Train + Prime-Interval Matched Filters)."""

    chirp_max_chi2: float
    chirp_best_f0_cpd: float
    chirp_best_fdot_cpd2: float
    chirp_gain_over_stationary: float
    pulse_max_chi2: float
    pulse_best_period_days: float
    pulse_best_duty: float
    pulse_best_phase: float
    prime_max_chi2: float
    prime_best_dt0_days: float
    prime_best_tref_days: float


@dataclass(frozen=True)
class DetectorCResult:
    """Output of Detector C (Cross-Pulsar Spatial-Correlation Veto)."""

    target_pulsar: str
    freq_cpd: float
    target_chi2: float
    n_other_pulsars: int
    other_excess_frac: float  # Fraction of other pulsars with chi2 > 9.21 (p < 0.01)
    monopole_chi2: float
    monopole_pval: float
    monopole_alignment: float  # Cosine similarity of target amp with array monopole
    dipole_chi2: float
    dipole_pval: float
    hd_zscore: float
    is_vetoed_common_mode: bool
    veto_reasons: Tuple[str, ...]


def matern32_covariance(
    dt_mat: np.ndarray,
    sigma: np.ndarray,
    efac: float,
    equad: float,
    amp_red: float,
    tau_red: float,
    jitter: float = 1e-18,
) -> np.ndarray:
    """Build Matérn-3/2 red-noise + EFAC/EQUAD white-noise covariance matrix."""
    x = np.sqrt(3.0) * np.abs(dt_mat) / tau_red
    K = (amp_red * amp_red) * (1.0 + x) * np.exp(-x)
    white_var = (efac * sigma) ** 2 + equad * equad + jitter
    K[np.diag_indices_from(K)] += white_var
    return K


def fit_gp_noise_model(
    t_days: np.ndarray,
    y: np.ndarray,
    sigma: np.ndarray,
    fixed_params: Optional[Tuple[float, float, float, float]] = None,
) -> GPNoiseModel:
    """Fit red+white GP noise model by maximizing exact marginal log-likelihood.

    Parameters are (efac, equad, amp_red, tau_red). Uses a fast coarse grid followed
    by bounded Powell/L-BFGS-B refinement so optimization is deterministic and robust.
    """
    t = np.asarray(t_days, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    sig = np.asarray(sigma, dtype=np.float64)
    if t.ndim != 1 or y_arr.shape != t.shape or sig.shape != t.shape:
        raise ValueError("t_days, y, sigma must be 1D arrays of identical length.")
    n = len(t)
    if n < 10:
        raise ValueError(f"Need at least 10 epochs for GP modeling, got {n}.")
    if np.any(sig <= 0) or not (np.all(np.isfinite(t)) and np.all(np.isfinite(y_arr)) and np.all(np.isfinite(sig))):
        raise ValueError("Inputs must be finite and sigma must be strictly positive.")

    t_mean = float(np.mean(t))
    t_c = t - t_mean
    span = float(np.max(t_c) - np.min(t_c))
    if span <= 0:
        raise ValueError("Time span must be strictly positive.")

    y_std = float(np.std(y_arr))
    scale = max(y_std, float(np.median(sig)), 1e-12)
    y_s = y_arr / scale
    sig_s = sig / scale
    dt_mat = np.abs(t_c[:, None] - t_c[None, :])
    ones = np.ones(n, dtype=np.float64)

    def neg_log_marg_lik(theta: np.ndarray) -> float:
        log_efac, log_equad, log_amp, log_tau = theta
        efac = np.exp(log_efac)
        equad = np.exp(log_equad)
        amp = np.exp(log_amp)
        tau = np.exp(log_tau)
        C = matern32_covariance(dt_mat, sig_s, efac, equad, amp, tau, jitter=1e-10)
        try:
            L = linalg.cholesky(C, lower=True, check_finite=False)
        except linalg.LinAlgError:
            return 1e30
        # Profile out constant mean in GLS marginal likelihood
        y_w = linalg.solve_triangular(L, y_s, lower=True, check_finite=False)
        o_w = linalg.solve_triangular(L, ones, lower=True, check_finite=False)
        o_norm2 = float(np.dot(o_w, o_w))
        if o_norm2 <= 0:
            return 1e30
        mu = float(np.dot(o_w, y_w)) / o_norm2
        r_w = y_w - mu * o_w
        logdet = 2.0 * float(np.sum(np.log(np.diag(L))))
        # REML marginal log-likelihood (includes log(1^T C^{-1} 1))
        nll = 0.5 * (float(np.dot(r_w, r_w)) + logdet + np.log(o_norm2) + (n - 1) * np.log(2.0 * np.pi))
        if not np.isfinite(nll):
            return 1e30
        return nll

    if fixed_params is not None:
        efac_f, equad_f, amp_f, tau_f = fixed_params
        best_theta = np.array(
            [
                np.log(max(efac_f, 1e-6)),
                np.log(max(equad_f / scale, 1e-8)),
                np.log(max(amp_f / scale, 1e-8)),
                np.log(max(tau_f, 1.0)),
            ],
            dtype=np.float64,
        )
        best_nll = neg_log_marg_lik(best_theta)
    else:
        bounds = [
            (np.log(0.2), np.log(10.0)),  # efac
            (np.log(1e-5), np.log(5.0)),  # equad / scale
            (np.log(1e-5), np.log(5.0)),  # amp_red / scale
            (np.log(30.0), np.log(max(3.0 * span, 200.0))),  # tau_red (days)
        ]
        # Deterministic coarse grid over (amp_red, tau_red) to avoid local minima
        candidates = [
            np.array([0.0, np.log(0.05), np.log(1e-4), np.log(300.0)]),
            np.array([0.0, np.log(0.1), np.log(0.3), np.log(200.0)]),
            np.array([0.0, np.log(0.1), np.log(0.8), np.log(800.0)]),
            np.array([0.0, np.log(0.3), np.log(0.8), np.log(min(2000.0, max(span, 250.0)))]),
        ]
        best_theta = candidates[0]
        best_nll = neg_log_marg_lik(best_theta)
        for cand in candidates[1:]:
            val = neg_log_marg_lik(cand)
            if val < best_nll:
                best_nll = val
                best_theta = cand

        res = optimize.minimize(
            neg_log_marg_lik,
            best_theta,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 60, "ftol": 1e-7},
        )
        if np.isfinite(res.fun) and res.fun < best_nll:
            best_nll = float(res.fun)
            best_theta = res.x

    efac = float(np.exp(best_theta[0]))
    equad = float(np.exp(best_theta[1]) * scale)
    amp_red = float(np.exp(best_theta[2]) * scale)
    tau_red = float(np.exp(best_theta[3]))

    # Reconstruct in physical units
    C = matern32_covariance(dt_mat, sig, efac, equad, amp_red, tau_red, jitter=(1e-10 * scale * scale))
    L = linalg.cholesky(C, lower=True, check_finite=False)
    L_inv = linalg.solve_triangular(L, np.eye(n, dtype=np.float64), lower=True, check_finite=False)
    o_w = L_inv @ ones
    u = o_w / np.linalg.norm(o_w)
    # P_perp @ L^{-1} = L^{-1} - u (u^T L^{-1})
    W = L_inv - np.outer(u, u @ L_inv)
    y_white_perp = W @ y_arr
    # Log marginal likelihood in physical units (adjust for scale Jacobian)
    log_ml = float(-best_nll - (n - 1) * np.log(scale))

    return GPNoiseModel(
        efac=efac,
        equad=equad,
        amp_red=amp_red,
        tau_red=tau_red,
        log_marginal_likelihood=log_ml,
        L=L,
        W=W,
        y_white_perp=y_white_perp,
        t_centered=t_c,
        t_mean=t_mean,
        span_days=span,
    )


def build_notch_mask(
    freqs_cpd: np.ndarray,
    span_days: float,
    notch_freqs_cpd: Sequence[float] = DEFAULT_NOTCH_FREQS_CPD,
    binary_pb_days: Optional[float] = None,
    half_width_bins: float = 2.0,
) -> np.ndarray:
    """Return boolean mask (True = clean frequency, False = notched astrophysical/ephemeris frequency)."""
    df_res = 1.0 / max(span_days, 1.0)
    hw = half_width_bins * df_res
    clean = np.ones(len(freqs_cpd), dtype=bool)
    for f0 in notch_freqs_cpd:
        clean &= np.abs(freqs_cpd - f0) > hw
    if binary_pb_days is not None and binary_pb_days > 0:
        f_orb = 1.0 / binary_pb_days
        f_max = float(np.max(freqs_cpd)) if len(freqs_cpd) > 0 else 0.0
        for k in range(1, 6):
            fk = k * f_orb
            if fk <= f_max + hw:
                clean &= np.abs(freqs_cpd - fk) > hw
    return clean


def gls_sinusoid_batch(
    gp: GPNoiseModel,
    freqs_cpd: np.ndarray,
    fdot_cpd2: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact GP-whitened GLS sinusoid/chirp projection across a batch of frequencies.

    Returns (chi2, alpha_hat, beta_hat, a, b, d) where precision matrix is [[a, d], [d, b]].
    """
    t = gp.t_centered
    phase = 2.0 * np.pi * (np.outer(t, freqs_cpd) + (0.5 * fdot_cpd2) * (t * t)[:, None])
    C_mat = gp.W @ np.cos(phase)
    S_mat = gp.W @ np.sin(phase)

    a = np.einsum("ij,ij->j", C_mat, C_mat)
    b = np.einsum("ij,ij->j", S_mat, S_mat)
    d = np.einsum("ij,ij->j", C_mat, S_mat)
    u = C_mat.T @ gp.y_white_perp
    v = S_mat.T @ gp.y_white_perp

    det = a * b - d * d
    valid = det > 1e-24 * np.maximum(a * b, 1.0)
    safe_det = np.where(valid, det, 1.0)

    alpha = np.where(valid, (b * u - d * v) / safe_det, 0.0)
    beta = np.where(valid, (a * v - d * u) / safe_det, 0.0)
    chi2 = np.where(valid, np.maximum(0.0, (b * u * u + a * v * v - 2.0 * d * u * v) / safe_det), 0.0)
    return chi2, alpha, beta, a, b, d


def detector_a_gp_ls_comb(
    gp: GPNoiseModel,
    f_min_cpd: Optional[float] = None,
    f_max_cpd: float = 1.0 / 30.0,
    oversample: float = 4.0,
    notch_freqs_cpd: Sequence[float] = DEFAULT_NOTCH_FREQS_CPD,
    binary_pb_days: Optional[float] = None,
    n_harmonics: int = 3,
) -> DetectorAResult:
    """Detector A: GP-whitened GLS Lomb-Scargle + Harmonic Comb detector."""
    if f_min_cpd is None:
        f_min_cpd = max(2.0 / gp.span_days, 1.0 / 2500.0)
    df = 1.0 / (oversample * gp.span_days)
    freqs = np.arange(f_min_cpd, f_max_cpd + 0.5 * df, df, dtype=np.float64)
    if len(freqs) < 5:
        raise ValueError("Frequency grid too sparse.")

    chi2, alpha, beta, _, _, _ = gls_sinusoid_batch(gp, freqs, fdot_cpd2=0.0)
    clean_mask = build_notch_mask(
        freqs,
        gp.span_days,
        notch_freqs_cpd=notch_freqs_cpd,
        binary_pb_days=binary_pb_days,
    )
    if not np.any(clean_mask):
        raise ValueError("All frequencies were masked out by notch filter.")

    masked_chi2 = np.where(clean_mask, chi2, -1.0)
    best_idx = int(np.argmax(masked_chi2))
    ls_max_chi2 = float(chi2[best_idx])
    ls_best_freq = float(freqs[best_idx])
    ls_best_amp = (float(alpha[best_idx]), float(beta[best_idx]))

    # Harmonic comb: sum_{k=1}^{K} chi2(k * f0) where all harmonics are clean and <= f_max
    max_f0 = f_max_cpd / n_harmonics
    f0_candidates = np.where((freqs <= max_f0) & clean_mask)[0]
    comb_max = 0.0
    comb_min2 = 0.0
    comb_best_f0 = ls_best_freq

    if len(f0_candidates) > 0:
        f0_vals = freqs[f0_candidates]
        # Map k * f0 onto nearest grid index
        k_indices = [
            np.clip(np.rint((k * f0_vals - freqs[0]) / df).astype(np.int64), 0, len(freqs) - 1)
            for k in range(1, n_harmonics + 1)
        ]
        all_clean = np.ones(len(f0_candidates), dtype=bool)
        harm_stack = np.zeros((n_harmonics, len(f0_candidates)), dtype=np.float64)
        for k_i, idxs in enumerate(k_indices):
            all_clean &= clean_mask[idxs]
            harm_stack[k_i] = chi2[idxs]

        if np.any(all_clean):
            comb_sums = np.sum(harm_stack, axis=0)
            comb_sums = np.where(all_clean, comb_sums, -1.0)
            c_idx = int(np.argmax(comb_sums))
            comb_max = float(comb_sums[c_idx])
            comb_best_f0 = float(f0_vals[c_idx])
            # Sum of non-dominant harmonics (guards against pure single-sinusoid leakage)
            h_vec = harm_stack[:, c_idx]
            comb_min2 = float(np.sum(h_vec) - np.max(h_vec))

    return DetectorAResult(
        ls_max_chi2=ls_max_chi2,
        ls_best_freq_cpd=ls_best_freq,
        ls_best_amp=ls_best_amp,
        comb_max_chi2=comb_max,
        comb_min2_chi2=comb_min2,
        comb_best_f0_cpd=comb_best_f0,
        n_clean_freqs=int(np.sum(clean_mask)),
        freqs_cpd=freqs,
        chi2_spectrum=chi2,
        clean_mask=clean_mask,
    )


def detector_b_chirp_pulsetrain_prime(
    gp: GPNoiseModel,
    f_min_cpd: Optional[float] = None,
    f_max_cpd: float = 1.0 / 30.0,
    notch_freqs_cpd: Sequence[float] = DEFAULT_NOTCH_FREQS_CPD,
    binary_pb_days: Optional[float] = None,
    stationary_ls_max: Optional[float] = None,
    min_pulse_hits: int = 5,
    max_single_point_share: float = 0.25,
) -> DetectorBResult:
    """Detector B: Matched-filter linear chirp, narrow-duty-cycle pulse train, and prime-interval beacon."""
    span = gp.span_days
    if f_min_cpd is None:
        f_min_cpd = max(2.0 / span, 1.0 / 2500.0)

    # --- B1: Linear frequency chirp matched filter ---
    # Step in f0 by 1/(2*span), step in fdot by 2/(span^2) so adjacent chirps overlap cleanly
    df_c = 1.0 / (2.0 * span)
    freqs_c = np.arange(f_min_cpd, f_max_cpd + 0.5 * df_c, df_c, dtype=np.float64)
    clean_c = build_notch_mask(
        freqs_c,
        span,
        notch_freqs_cpd=notch_freqs_cpd,
        binary_pb_days=binary_pb_days,
    )
    # Chirp rates spanning +-12 Fourier bins across the total observation span, excluding 0
    dfdot = 2.0 / (span * span)
    fdot_grid = np.concatenate(
        [
            np.arange(-6, 0, dtype=np.float64) * dfdot,
            np.arange(1, 7, dtype=np.float64) * dfdot,
        ]
    )
    chirp_max = 0.0
    chirp_best_f0 = float(freqs_c[0])
    chirp_best_fdot = float(fdot_grid[0])

    for fdot in fdot_grid:
        c2, _, _, _, _, _ = gls_sinusoid_batch(gp, freqs_c, fdot_cpd2=float(fdot))
        # Ensure neither start nor end instantaneous frequency falls inside a notch
        f_start = freqs_c - 0.5 * fdot * span
        f_end = freqs_c + 0.5 * fdot * span
        valid_c = clean_c & (f_start > 0.5 * f_min_cpd) & (f_end > 0.5 * f_min_cpd)
        c2_masked = np.where(valid_c, c2, -1.0)
        idx = int(np.argmax(c2_masked))
        if c2_masked[idx] > chirp_max:
            chirp_max = float(c2_masked[idx])
            chirp_best_f0 = float(freqs_c[idx])
            chirp_best_fdot = float(fdot)

    if stationary_ls_max is None:
        c2_0, _, _, _, _, _ = gls_sinusoid_batch(gp, freqs_c, fdot_cpd2=0.0)
        stationary_ls_max = float(np.max(np.where(clean_c, c2_0, 0.0)))
    chirp_gain = float(chirp_max - stationary_ls_max)

    # --- B2: Narrow-duty-cycle periodic pulse-train matched filter ---
    # Search periods where at least 3 cycles fit in the span and period >= 40 days
    p_min = max(40.0, 1.0 / f_max_cpd)
    p_max = min(span / 3.0, 1.0 / f_min_cpd)
    pulse_max = 0.0
    pulse_best_p = p_min
    pulse_best_d = 0.10
    pulse_best_phi = 0.0

    if p_max > p_min:
        # Uniform in frequency with modest oversampling for sharp pulses
        df_p = 1.0 / (2.0 * span)
        f_p = np.arange(1.0 / p_max, 1.0 / p_min + 0.5 * df_p, df_p, dtype=np.float64)
        clean_p = build_notch_mask(
            f_p,
            span,
            notch_freqs_cpd=notch_freqs_cpd,
            binary_pb_days=binary_pb_days,
        )
        f_p = f_p[clean_p]
        t = gp.t_centered
        y_wp = gp.y_white_perp

        for duty in (0.06, 0.12):
            sigma_phi = duty / 2.354820045
            n_phases = int(round(1.0 / (0.5 * duty)))
            phases = np.linspace(0.0, 1.0, n_phases, endpoint=False)
            # Process in chunks to keep memory small
            for f_val in f_p:
                raw_phi = (t * f_val) % 1.0
                # shape (N, n_phases)
                dphi = raw_phi[:, None] - phases[None, :]
                dphi = dphi - np.rint(dphi)
                T_mat = np.exp(-0.5 * (dphi / sigma_phi) ** 2)
                # Guard against single-TOA outlier dominating the template
                hits = np.sum(T_mat > 0.25, axis=0)
                t_energy = np.sum(T_mat * T_mat, axis=0)
                max_share = np.max(T_mat * T_mat, axis=0) / np.maximum(t_energy, 1e-30)
                valid = (hits >= min_pulse_hits) & (max_share <= max_single_point_share)
                if not np.any(valid):
                    continue
                T_sub = T_mat[:, valid]
                TW = gp.W @ T_sub
                denom = np.einsum("ij,ij->j", TW, TW)
                numer = TW.T @ y_wp
                chi2_p = np.where(denom > 1e-24, (numer * numer) / np.maximum(denom, 1e-24), 0.0)
                j_best = int(np.argmax(chi2_p))
                if chi2_p[j_best] > pulse_max:
                    pulse_max = float(chi2_p[j_best])
                    pulse_best_p = float(1.0 / f_val)
                    pulse_best_d = float(duty)
                    pulse_best_phi = float(phases[valid][j_best])

    # --- B3: Prime-interval aperiodic beacon matched filter ---
    # Base cadence dt0 from 25 days up to span / 22 (so primes up to >= 23 fit inside span).
    # Using PRIMES_12 (max prime 37) with width = max(12.0, 0.30 * dt0) and 140 log-spaced dt0
    # points guarantees phase slip <= 0.4 * width even at the 12th prime (37 * dt0).
    prime_max = 0.0
    prime_best_dt0 = 30.0
    prime_best_tref = 0.0
    t = gp.t_centered
    t_min_c = float(np.min(t))
    t_max_c = float(np.max(t))
    y_wp = gp.y_white_perp

    dt0_max = max(35.0, span / 22.0)
    dt0_grid = np.geomspace(25.0, dt0_max, 140)
    for dt0 in dt0_grid:
        width = max(12.0, 0.30 * dt0)
        tref_start = t_min_c - 2.0 * dt0
        tref_end = t_min_c + 0.20 * span
        n_tref = max(12, int(np.ceil((tref_end - tref_start) / (0.85 * width))))
        n_tref = min(n_tref, 72)
        tref_grid = np.linspace(tref_start, tref_end, n_tref)
        templates = []
        valid_trefs = []
        for tref in tref_grid:
            centers = tref + PRIMES_12 * dt0
            in_span = centers[(centers >= t_min_c - width) & (centers <= t_max_c + width)]
            if len(in_span) < 6:
                continue
            dist2 = (t[:, None] - in_span[None, :]) ** 2
            prime_covered = np.sum(np.min(dist2, axis=0) <= (1.5 * width) ** 2)
            if prime_covered < 6:
                continue
            h = np.sum(np.exp(-0.5 * dist2 / (width * width)), axis=1)
            h_e = float(np.dot(h, h))
            if h_e <= 1e-12:
                continue
            if float(np.max(h * h)) / h_e > max_single_point_share:
                continue
            templates.append(h)
            valid_trefs.append(float(tref))
        if not templates:
            continue
        H_mat = np.column_stack(templates)
        HW = gp.W @ H_mat
        denom = np.einsum("ij,ij->j", HW, HW)
        numer = HW.T @ y_wp
        chi2_pr = np.where(denom > 1e-24, (numer * numer) / np.maximum(denom, 1e-24), 0.0)
        j_best = int(np.argmax(chi2_pr))
        if chi2_pr[j_best] > prime_max:
            prime_max = float(chi2_pr[j_best])
            prime_best_dt0 = float(dt0)
            prime_best_tref = valid_trefs[j_best]

    return DetectorBResult(
        chirp_max_chi2=chirp_max,
        chirp_best_f0_cpd=chirp_best_f0,
        chirp_best_fdot_cpd2=chirp_best_fdot,
        chirp_gain_over_stationary=chirp_gain,
        pulse_max_chi2=pulse_max,
        pulse_best_period_days=pulse_best_p,
        pulse_best_duty=pulse_best_d,
        pulse_best_phase=pulse_best_phi,
        prime_max_chi2=prime_max,
        prime_best_dt0_days=prime_best_dt0,
        prime_best_tref_days=prime_best_tref,
    )


def hellings_downs(cos_theta: np.ndarray) -> np.ndarray:
    """Hellings-Downs overlap reduction function Gamma(theta) for distinct pulsar pairs."""
    x = np.clip(0.5 * (1.0 - cos_theta), 1e-12, 1.0)
    return 0.5 - 0.25 * x + 1.5 * x * np.log(x)


def sky_unit_vector(ra_rad: float, dec_rad: float) -> np.ndarray:
    """Convert (RA, Dec) in radians to 3D unit vector on the celestial sphere."""
    cd = np.cos(dec_rad)
    return np.array([cd * np.cos(ra_rad), cd * np.sin(ra_rad), np.sin(dec_rad)], dtype=np.float64)


def detector_c_spatial_veto(
    target_pulsar: str,
    freq_cpd: float,
    gps_by_pulsar: Dict[str, GPNoiseModel],
    sky_vecs_by_pulsar: Dict[str, np.ndarray],
    t_ref_global: float = 56000.0,
    fdot_cpd2: float = 0.0,
    pval_veto_threshold: float = 1e-3,
    hd_z_veto_threshold: float = 3.5,
    excess_frac_veto_threshold: float = 0.15,
) -> DetectorCResult:
    """Detector C: Cross-pulsar spatial-correlation veto at a common global phase reference.

    Evaluates exact GLS quadrature amplitudes (alpha_j, beta_j) and 2x2 precision matrices
    at a shared global epoch t_ref_global so phase coherence across pulsars is preserved.
    Tests Monopole (clock), Dipole (solar-system ephemeris), and Hellings-Downs (GW) modes
    using leave-one-out array statistics (excluding target_pulsar) plus array-wide HD.
    """
    if target_pulsar not in gps_by_pulsar:
        raise KeyError(f"Target pulsar {target_pulsar} not in array.")

    # Shift frequency from target pulsar's mean epoch to t_ref_global when fdot != 0
    # so the instantaneous frequency at t_mean_target remains exactly freq_cpd.
    t_mean_target = gps_by_pulsar[target_pulsar].t_mean
    freq_at_ref = freq_cpd + fdot_cpd2 * (t_ref_global - t_mean_target)

    amps: Dict[str, np.ndarray] = {}
    precs: Dict[str, np.ndarray] = {}
    chi2s: Dict[str, float] = {}

    for name, gp in gps_by_pulsar.items():
        # Shift time to common global reference epoch t_ref_global so phases align across pulsars
        t_glob = (gp.t_centered + gp.t_mean) - t_ref_global
        phase = 2.0 * np.pi * (t_glob * freq_at_ref + 0.5 * fdot_cpd2 * t_glob * t_glob)
        c_w = gp.W @ np.cos(phase)
        s_w = gp.W @ np.sin(phase)
        a = float(np.dot(c_w, c_w))
        b = float(np.dot(s_w, s_w))
        d = float(np.dot(c_w, s_w))
        u = float(np.dot(c_w, gp.y_white_perp))
        v = float(np.dot(s_w, gp.y_white_perp))
        det = a * b - d * d
        if det <= 1e-24 * max(a * b, 1.0):
            amps[name] = np.zeros(2, dtype=np.float64)
            precs[name] = np.zeros((2, 2), dtype=np.float64)
            chi2s[name] = 0.0
        else:
            alpha = (b * u - d * v) / det
            beta = (a * v - d * u) / det
            amps[name] = np.array([alpha, beta], dtype=np.float64)
            precs[name] = np.array([[a, d], [d, b]], dtype=np.float64)
            chi2s[name] = max(0.0, float((b * u * u + a * v * v - 2.0 * d * u * v) / det))

    others = [p for p in gps_by_pulsar if p != target_pulsar]
    n_other = len(others)
    if n_other < 4:
        return DetectorCResult(
            target_pulsar=target_pulsar,
            freq_cpd=freq_cpd,
            target_chi2=chi2s[target_pulsar],
            n_other_pulsars=n_other,
            other_excess_frac=0.0,
            monopole_chi2=0.0,
            monopole_pval=1.0,
            monopole_alignment=0.0,
            dipole_chi2=0.0,
            dipole_pval=1.0,
            hd_zscore=0.0,
            is_vetoed_common_mode=False,
            veto_reasons=(),
        )

    other_excess_frac = float(np.mean([chi2s[p] > 9.21034 for p in others]))

    # 1. Monopole (Clock error): common a_mono across all j != target
    prec_sum = np.zeros((2, 2), dtype=np.float64)
    rhs_sum = np.zeros(2, dtype=np.float64)
    for p in others:
        prec_sum += precs[p]
        rhs_sum += precs[p] @ amps[p]
    try:
        a_mono = linalg.solve(prec_sum + 1e-24 * np.eye(2), rhs_sum)
        mono_chi2 = max(0.0, float(rhs_sum @ a_mono))
    except linalg.LinAlgError:
        a_mono = np.zeros(2, dtype=np.float64)
        mono_chi2 = 0.0
    mono_pval = float(stats.chi2.sf(mono_chi2, df=2))

    a_t = amps[target_pulsar]
    denom_align = float(np.linalg.norm(a_t) * np.linalg.norm(a_mono))
    mono_align = float(np.dot(a_t, a_mono) / denom_align) if denom_align > 0 else 0.0

    # 2. Dipole (Solar-System Ephemeris error): a_j = (d_c . n_j, d_s . n_j) -> 6 parameters
    # Parameter vector theta = [d_cx, d_cy, d_cz, d_sx, d_sy, d_sz]
    # Design matrix for pulsar j is M_j (2x6) = [[n_j^T, 0], [0, n_j^T]]
    H_dip = np.zeros((6, 6), dtype=np.float64)
    g_dip = np.zeros(6, dtype=np.float64)
    for p in others:
        n_vec = sky_vecs_by_pulsar[p]
        M_j = np.zeros((2, 6), dtype=np.float64)
        M_j[0, :3] = n_vec
        M_j[1, 3:] = n_vec
        P_j = precs[p]
        H_dip += M_j.T @ P_j @ M_j
        g_dip += M_j.T @ (P_j @ amps[p])
    try:
        theta_dip = linalg.solve(H_dip + 1e-24 * np.eye(6), g_dip)
        dip_chi2 = max(0.0, float(g_dip @ theta_dip))
    except linalg.LinAlgError:
        dip_chi2 = 0.0
    dip_pval = float(stats.chi2.sf(dip_chi2, df=6))

    # 3. Hellings-Downs (GW) cross-correlation across leave-one-out pulsar pairs (j, k != target)
    # Using leave-one-out ensures a massive localized beacon on target_pulsar cannot inflate
    # the variance of hd_z and trigger a false common-mode veto.
    # Whitened 2D amplitude vectors z_j = P_j^{1/2} a_j ~ N(0, I_2) under null;
    # symmetric square root preserves phase orientation across pulsars.
    z_vecs = []
    n_vecs = []
    for p in others:
        P_j = precs[p]
        vals, vecs = linalg.eigh(P_j)
        vals = np.maximum(vals, 0.0)
        P_half = (vecs * np.sqrt(vals)) @ vecs.T
        z_vecs.append(P_half @ amps[p])
        n_vecs.append(sky_vecs_by_pulsar[p])
    Z = np.vstack(z_vecs)  # (N_other, 2)
    N_sky = np.vstack(n_vecs)  # (N_other, 3)

    rho_mat = Z @ Z.T  # (N_other, N_other)
    cos_mat = np.clip(N_sky @ N_sky.T, -1.0, 1.0)
    iu = np.triu_indices(len(others), k=1)
    rho_pairs = rho_mat[iu]
    gamma_pairs = hellings_downs(cos_mat[iu])
    # Under null, pairs have Var(rho_jk) = 2 and are uncorrelated across distinct pairs
    # Optimal HD linear statistic: S = sum(gamma * rho) / sqrt(2 * sum(gamma^2))
    hd_denom = np.sqrt(2.0 * float(np.sum(gamma_pairs * gamma_pairs)))
    hd_z = float(np.sum(gamma_pairs * rho_pairs) / hd_denom) if hd_denom > 0 else 0.0

    reasons: List[str] = []
    if mono_pval < pval_veto_threshold:
        reasons.append(f"monopole_clock(p={mono_pval:.2e})")
    if dip_pval < pval_veto_threshold:
        reasons.append(f"dipole_ephemeris(p={dip_pval:.2e})")
    if abs(hd_z) > hd_z_veto_threshold:
        reasons.append(f"hellings_downs(Z={hd_z:.2f})")
    if other_excess_frac > excess_frac_veto_threshold:
        reasons.append(f"array_excess(frac={other_excess_frac:.2f})")

    return DetectorCResult(
        target_pulsar=target_pulsar,
        freq_cpd=freq_cpd,
        target_chi2=chi2s[target_pulsar],
        n_other_pulsars=n_other,
        other_excess_frac=other_excess_frac,
        monopole_chi2=mono_chi2,
        monopole_pval=mono_pval,
        monopole_alignment=mono_align,
        dipole_chi2=dip_chi2,
        dipole_pval=dip_pval,
        hd_zscore=hd_z,
        is_vetoed_common_mode=len(reasons) > 0,
        veto_reasons=tuple(reasons),
    )
