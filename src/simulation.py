"""Synthetic pulsar timing noise generator, planted-beacon injector, and null-control generators."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import linalg

from .detectors import (
    GPNoiseModel,
    PRIMES_12,
    hellings_downs,
    matern32_covariance,
    sky_unit_vector,
)


@dataclass(frozen=True)
class SyntheticPulsar:
    name: str
    t_days: np.ndarray
    y: np.ndarray
    sigma: np.ndarray
    sky_vec: np.ndarray
    true_params: Dict[str, float]


def generate_uneven_cadence(
    rng: np.random.Generator,
    n_epochs: int = 160,
    span_days: float = 4500.0,
    t_start: float = 53500.0,
    seasonal_gap_frac: float = 0.08,
) -> np.ndarray:
    """Generate realistic uneven pulsar timing cadence with jitter and optional annual solar-conjunction gaps."""
    # Draw more candidate epochs than needed, apply seasonal gap mask, then subsample
    n_raw = int(n_epochs * 1.35)
    t_raw = np.sort(t_start + rng.uniform(0.0, span_days, size=n_raw))
    if seasonal_gap_frac > 0:
        gap_phase = rng.uniform(0.0, 1.0)
        year_phase = ((t_raw / 365.25) - gap_phase) % 1.0
        keep = year_phase > seasonal_gap_frac
        t_raw = t_raw[keep]
    if len(t_raw) >= n_epochs:
        idx = np.sort(rng.choice(len(t_raw), size=n_epochs, replace=False))
        t = t_raw[idx]
    else:
        t = t_raw
    # Enforce minimum separation of 1.0 day (epoch-averaged TOAs)
    for i in range(1, len(t)):
        if t[i] - t[i - 1] < 1.0:
            t[i] = t[i - 1] + 1.0 + rng.uniform(0.1, 1.5)
    return t


def generate_red_white_noise(
    rng: np.random.Generator,
    t_days: np.ndarray,
    sigma_median: float = 0.5e-6,
    efac: float = 1.05,
    equad: float = 0.1e-6,
    amp_red: float = 0.8e-6,
    tau_red: float = 500.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate heteroscedastic white noise + Matérn-3/2 red noise residuals."""
    n = len(t_days)
    # Log-normal TOA uncertainties spanning ~0.3x to ~3x median
    sigma = sigma_median * np.exp(rng.normal(0.0, 0.45, size=n))
    t_c = t_days - np.mean(t_days)
    dt_mat = np.abs(t_c[:, None] - t_c[None, :])
    C = matern32_covariance(dt_mat, sigma, efac, equad, amp_red, tau_red, jitter=(1e-12 * sigma_median * sigma_median))
    L = linalg.cholesky(C, lower=True, check_finite=False)
    y = L @ rng.standard_normal(n)
    return y, sigma


def inject_sinusoid(
    t_days: np.ndarray,
    amp: float,
    freq_cpd: float,
    phase_rad: float = 0.0,
    t_ref: Optional[float] = None,
) -> np.ndarray:
    t0 = float(np.mean(t_days)) if t_ref is None else t_ref
    return amp * np.cos(2.0 * np.pi * freq_cpd * (t_days - t0) + phase_rad)


def inject_harmonic_comb(
    t_days: np.ndarray,
    amp: float,
    f0_cpd: float,
    n_harmonics: int = 3,
    phases: Optional[np.ndarray] = None,
    t_ref: Optional[float] = None,
) -> np.ndarray:
    t0 = float(np.mean(t_days)) if t_ref is None else t_ref
    if phases is None:
        phases = np.zeros(n_harmonics, dtype=np.float64)
    sig = np.zeros_like(t_days, dtype=np.float64)
    # Equal-power harmonics scaled so total RMS matches amp / sqrt(2)
    a_k = amp / np.sqrt(n_harmonics)
    for k in range(1, n_harmonics + 1):
        sig += a_k * np.cos(2.0 * np.pi * (k * f0_cpd) * (t_days - t0) + phases[k - 1])
    return sig


def inject_linear_chirp(
    t_days: np.ndarray,
    amp: float,
    f0_cpd: float,
    fdot_cpd2: float,
    phase_rad: float = 0.0,
    t_ref: Optional[float] = None,
) -> np.ndarray:
    t0 = float(np.mean(t_days)) if t_ref is None else t_ref
    dt = t_days - t0
    return amp * np.cos(2.0 * np.pi * (f0_cpd * dt + 0.5 * fdot_cpd2 * dt * dt) + phase_rad)


def inject_pulse_train(
    t_days: np.ndarray,
    amp: float,
    period_days: float,
    duty: float = 0.08,
    phase_0: float = 0.25,
    t_ref: Optional[float] = None,
) -> np.ndarray:
    t0 = float(np.mean(t_days)) if t_ref is None else t_ref
    dt = t_days - t0
    phi = ((dt / period_days) - phase_0) % 1.0
    dphi = phi - np.rint(phi)
    sigma_phi = duty / 2.354820045
    return amp * np.exp(-0.5 * (dphi / sigma_phi) ** 2)


def inject_prime_beacon(
    t_days: np.ndarray,
    amp: float,
    dt0_days: float,
    t_ref_centered: float,
) -> np.ndarray:
    t_c = t_days - np.mean(t_days)
    width = max(12.0, 0.30 * dt0_days)
    centers = t_ref_centered + PRIMES_12 * dt0_days
    in_span = centers[(centers >= np.min(t_c) - width) & (centers <= np.max(t_c) + width)]
    if len(in_span) == 0:
        return np.zeros_like(t_days, dtype=np.float64)
    dist2 = (t_c[:, None] - in_span[None, :]) ** 2
    return amp * np.sum(np.exp(-0.5 * dist2 / (width * width)), axis=1)


def generate_whitened_phase_scrambled_null(
    gp: GPNoiseModel,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate a red-noise-preserving null realization by phase-scrambling whitened residuals.

    Maps y -> w = L^{-1} y (approximately i.i.d. white noise), randomizes FFT phases of w
    (preserving exact power spectrum & variance), and re-colors via L @ w_scr.
    """
    n = len(gp.t_centered)
    # Recover raw whitened vector w = L^{-1} y from y_white_perp (mean is projected out anyway)
    w = gp.y_white_perp.copy()
    W_fft = np.fft.rfft(w)
    # Keep DC and Nyquist real; randomize phases of interior frequencies
    rand_phases = rng.uniform(0.0, 2.0 * np.pi, size=len(W_fft))
    rand_phases[0] = 0.0
    if n % 2 == 0:
        rand_phases[-1] = 0.0
    W_scr = np.abs(W_fft) * np.exp(1j * rand_phases)
    w_scr = np.fft.irfft(W_scr, n=n)
    # Re-scale to exact L2 norm of w so empirical variance is preserved
    norm_w = float(np.linalg.norm(w))
    norm_s = float(np.linalg.norm(w_scr))
    if norm_s > 0:
        w_scr *= norm_w / norm_s
    return gp.L @ w_scr


def generate_time_shuffled_null(
    y: np.ndarray,
    sigma: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Randomly permute (y, sigma) pairs across epochs."""
    perm = rng.permutation(len(y))
    return y[perm].copy(), sigma[perm].copy()


def generate_synthetic_array(
    rng: np.random.Generator,
    n_pulsars: int = 24,
    n_epochs: int = 120,
    span_days: float = 4000.0,
    mode: str = "null",
    freq_cpd: float = 0.0085,
    amp: float = 1.5e-6,
    t_ref_global: float = 56000.0,
) -> List[SyntheticPulsar]:
    """Generate a synthetic pulsar timing array for testing Detector C (spatial correlation veto).

    Modes:
      - 'null': independent red+white noise in all pulsars
      - 'localized': strong sinusoid injected ONLY into pulsar 0
      - 'monopole': identical-phase clock signal injected into ALL pulsars
      - 'dipole': solar-system ephemeris dipole signal (d . n_j) injected into ALL pulsars
      - 'hd': Hellings-Downs correlated GW sinusoid injected across ALL pulsars
    """
    pulsars: List[SyntheticPulsar] = []
    # Random isotropic sky positions
    ra = rng.uniform(0.0, 2.0 * np.pi, size=n_pulsars)
    sin_dec = rng.uniform(-1.0, 1.0, size=n_pulsars)
    dec = np.arcsin(sin_dec)
    sky_vecs = [sky_unit_vector(float(ra[i]), float(dec[i])) for i in range(n_pulsars)]

    # Precompute HD correlated quadrature amplitudes if mode == 'hd'
    hd_amps = None
    if mode == "hd":
        N_mat = np.vstack(sky_vecs)
        cos_mat = np.clip(N_mat @ N_mat.T, -1.0, 1.0)
        Gamma = hellings_downs(cos_mat)
        np.fill_diagonal(Gamma, 1.0)
        # Ensure PSD (HD matrix is theoretically PSD; clip tiny numerical negatives)
        eigvals, eigvecs = linalg.eigh(Gamma)
        eigvals = np.maximum(eigvals, 1e-8)
        G_half = (eigvecs * np.sqrt(eigvals)) @ eigvecs.T
        hd_amps = amp * (G_half @ rng.standard_normal((n_pulsars, 2)))

    dip_c = rng.normal(0.0, 1.0, size=3)
    dip_c /= np.linalg.norm(dip_c)
    dip_s = rng.normal(0.0, 1.0, size=3)
    dip_s /= np.linalg.norm(dip_s)
    mono_phase = float(rng.uniform(0.0, 2.0 * np.pi))

    for i in range(n_pulsars):
        t = generate_uneven_cadence(rng, n_epochs=n_epochs, span_days=span_days)
        y, sig = generate_red_white_noise(
            rng,
            t,
            sigma_median=0.4e-6,
            efac=1.0,
            equad=0.05e-6,
            amp_red=0.5e-6,
            tau_red=450.0,
        )
        dt_g = t - t_ref_global
        if mode == "localized" and i == 0:
            y = y + amp * np.cos(2.0 * np.pi * freq_cpd * dt_g + mono_phase)
        elif mode == "monopole":
            y = y + amp * np.cos(2.0 * np.pi * freq_cpd * dt_g + mono_phase)
        elif mode == "dipole":
            ac = amp * float(np.dot(dip_c, sky_vecs[i]))
            as_ = amp * float(np.dot(dip_s, sky_vecs[i]))
            y = y + ac * np.cos(2.0 * np.pi * freq_cpd * dt_g) + as_ * np.sin(2.0 * np.pi * freq_cpd * dt_g)
        elif mode == "hd" and hd_amps is not None:
            ac, as_ = hd_amps[i, 0], hd_amps[i, 1]
            y = y + ac * np.cos(2.0 * np.pi * freq_cpd * dt_g) + as_ * np.sin(2.0 * np.pi * freq_cpd * dt_g)

        pulsars.append(
            SyntheticPulsar(
                name=f"SYN_{i:02d}",
                t_days=t,
                y=y,
                sigma=sig,
                sky_vec=sky_vecs[i],
                true_params={"mode": 0.0, "freq_cpd": freq_cpd, "amp": amp},
            )
        )
    return pulsars
