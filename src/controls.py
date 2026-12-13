"""Swarm-the-Nulls control suite: >=2,000 synthetic planted-beacon injections,
>=2,000 phase-scrambled / time-shuffled null controls, and 200 array-level Detector C controls.

Runs strictly on synthetic data BEFORE unblinding real NANOGrav 15-yr residuals.
Uses at most 3 worker processes per SWARM_IT_RULES.md #9.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from .detectors import (
    F_YEAR,
    detector_a_gp_ls_comb,
    detector_b_chirp_pulsetrain_prime,
    detector_c_spatial_veto,
    fit_gp_noise_model,
)
from .simulation import (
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


def _pick_clean_freq(rng: np.random.Generator, f_min: float, f_max: float, span: float) -> float:
    """Sample a frequency outside the annual notch bands (1..4 / yr)."""
    hw = 2.5 / span
    for _ in range(100):
        f = float(rng.uniform(f_min, f_max))
        if all(abs(f - k * F_YEAR) > hw for k in (1, 2, 3, 4)):
            return f
    return 0.0073


def _run_null_batch(args: Tuple[int, int, str]) -> List[Dict[str, float]]:
    """Run a batch of null control trials (either 'phase_scrambled' or 'time_shuffled')."""
    seed, n_trials, null_type = args
    rng = np.random.default_rng(seed)
    out: List[Dict[str, float]] = []
    for _ in range(n_trials):
        n_ep = int(rng.integers(100, 180))
        span = float(rng.uniform(3000.0, 5200.0))
        t = generate_uneven_cadence(rng, n_epochs=n_ep, span_days=span, seasonal_gap_frac=0.08)
        sig_med = float(10.0 ** rng.uniform(-6.7, -6.0))
        amp_red = float(sig_med * rng.uniform(0.3, 2.5))
        tau_red = float(rng.uniform(250.0, 1200.0))
        y, sig = generate_red_white_noise(
            rng, t, sigma_median=sig_med, efac=1.05, equad=0.1 * sig_med, amp_red=amp_red, tau_red=tau_red
        )
        if null_type == "phase_scrambled":
            gp0 = fit_gp_noise_model(t, y, sig)
            y_null = generate_whitened_phase_scrambled_null(gp0, rng)
            gp = fit_gp_noise_model(t, y_null, sig, fixed_params=(gp0.efac, gp0.equad, gp0.amp_red, gp0.tau_red))
        else:
            y_null, sig_null = generate_time_shuffled_null(y, sig, rng)
            gp = fit_gp_noise_model(t, y_null, sig_null)

        res_a = detector_a_gp_ls_comb(gp)
        res_b = detector_b_chirp_pulsetrain_prime(gp, stationary_ls_max=res_a.ls_max_chi2)
        out.append(
            {
                "ls_max_chi2": res_a.ls_max_chi2,
                "comb_max_chi2": res_a.comb_max_chi2,
                "comb_min2_chi2": res_a.comb_min2_chi2,
                "chirp_max_chi2": res_b.chirp_max_chi2,
                "chirp_gain": res_b.chirp_gain_over_stationary,
                "pulse_max_chi2": res_b.pulse_max_chi2,
                "prime_max_chi2": res_b.prime_max_chi2,
            }
        )
    return out


def _run_injection_batch(args: Tuple[int, int, str]) -> List[Dict[str, Any]]:
    """Run a batch of synthetic planted-beacon injections across varying SNR, period, chirp, duty."""
    seed, n_trials, signal_type = args
    rng = np.random.default_rng(seed)
    out: List[Dict[str, Any]] = []
    for _ in range(n_trials):
        n_ep = int(rng.integers(110, 180))
        span = float(rng.uniform(3200.0, 5200.0))
        t = generate_uneven_cadence(rng, n_epochs=n_ep, span_days=span, seasonal_gap_frac=0.08)
        sig_med = float(10.0 ** rng.uniform(-6.7, -6.1))
        amp_red = float(sig_med * rng.uniform(0.3, 2.0))
        tau_red = float(rng.uniform(300.0, 1200.0))
        y_noise, sig = generate_red_white_noise(
            rng, t, sigma_median=sig_med, efac=1.05, equad=0.1 * sig_med, amp_red=amp_red, tau_red=tau_red
        )
        actual_span = float(np.max(t) - np.min(t))
        # Vary injection amplitude across moderate-to-strong SNR relative to per-epoch white noise
        snr_factor = float(rng.uniform(1.8, 5.5))
        amp = snr_factor * sig_med

        if signal_type == "sinusoid":
            f0 = _pick_clean_freq(rng, 0.0015, 0.028, actual_span)
            phase = float(rng.uniform(0.0, 2.0 * np.pi))
            y = y_noise + inject_sinusoid(t, amp=amp, freq_cpd=f0, phase_rad=phase)
        elif signal_type == "comb":
            f0 = _pick_clean_freq(rng, 0.0015, 0.0095, actual_span)
            # Ensure 2*f0 and 3*f0 are also clean
            hw = 2.5 / actual_span
            while any(abs(k * f0 - m * F_YEAR) <= hw for k in (1, 2, 3) for m in (1, 2, 3, 4)):
                f0 = _pick_clean_freq(rng, 0.0015, 0.0095, actual_span)
            phases = rng.uniform(0.0, 2.0 * np.pi, size=3)
            y = y_noise + inject_harmonic_comb(t, amp=amp * 1.4, f0_cpd=f0, n_harmonics=3, phases=phases)
        elif signal_type == "chirp":
            f0 = _pick_clean_freq(rng, 0.004, 0.025, actual_span)
            sign = float(rng.choice([-1.0, 1.0]))
            bins_drift = float(rng.uniform(4.0, 10.0))
            fdot = sign * bins_drift / (actual_span * actual_span)
            phase = float(rng.uniform(0.0, 2.0 * np.pi))
            y = y_noise + inject_linear_chirp(t, amp=amp * 1.15, f0_cpd=f0, fdot_cpd2=fdot, phase_rad=phase)
        elif signal_type == "pulse_train":
            f0 = _pick_clean_freq(rng, 0.002, 0.022, actual_span)
            period = 1.0 / f0
            duty = float(rng.uniform(0.05, 0.13))
            phase0 = float(rng.uniform(0.0, 1.0))
            y = y_noise + inject_pulse_train(t, amp=amp * 2.2, period_days=period, duty=duty, phase_0=phase0)
        elif signal_type == "prime":
            dt0 = float(rng.uniform(30.0, min(140.0, actual_span / 26.0)))
            t_c = t - np.mean(t)
            tref = float(np.min(t_c) + rng.uniform(-0.5 * dt0, 0.15 * actual_span))
            y = y_noise + inject_prime_beacon(t, amp=amp * 2.4, dt0_days=dt0, t_ref_centered=tref)
        else:
            raise ValueError(f"Unknown signal_type: {signal_type}")

        gp = fit_gp_noise_model(t, y, sig)
        res_a = detector_a_gp_ls_comb(gp)
        res_b = detector_b_chirp_pulsetrain_prime(gp, stationary_ls_max=res_a.ls_max_chi2)
        out.append(
            {
                "signal_type": signal_type,
                "snr_factor": snr_factor,
                "ls_max_chi2": res_a.ls_max_chi2,
                "comb_max_chi2": res_a.comb_max_chi2,
                "comb_min2_chi2": res_a.comb_min2_chi2,
                "chirp_max_chi2": res_b.chirp_max_chi2,
                "chirp_gain": res_b.chirp_gain_over_stationary,
                "pulse_max_chi2": res_b.pulse_max_chi2,
                "prime_max_chi2": res_b.prime_max_chi2,
            }
        )
    return out


def _run_spatial_veto_batch(args: Tuple[int, int, str]) -> List[Dict[str, Any]]:
    """Run synthetic 24-pulsar array trials for Detector C spatial veto validation."""
    seed, n_trials, mode = args
    rng = np.random.default_rng(seed)
    out: List[Dict[str, Any]] = []
    for _ in range(n_trials):
        freq = _pick_clean_freq(rng, 0.003, 0.022, 4000.0)
        amp = 2.0e-6 if mode in ("localized", "hd") else 1.4e-6
        psrs = generate_synthetic_array(rng, n_pulsars=24, n_epochs=95, span_days=4000.0, mode=mode, freq_cpd=freq, amp=amp)
        gps = {
            p.name: fit_gp_noise_model(p.t_days, p.y, p.sigma, fixed_params=(1.0, 0.05e-6, 0.5e-6, 450.0))
            for p in psrs
        }
        sky = {p.name: p.sky_vec for p in psrs}
        res_c = detector_c_spatial_veto("SYN_00", freq, gps, sky)
        out.append(
            {
                "mode": mode,
                "target_chi2": res_c.target_chi2,
                "monopole_pval": res_c.monopole_pval,
                "dipole_pval": res_c.dipole_pval,
                "hd_zscore": res_c.hd_zscore,
                "other_excess_frac": res_c.other_excess_frac,
                "is_vetoed": res_c.is_vetoed_common_mode,
            }
        )
    return out


def run_swarm_controls(
    n_null_phase: int = 1000,
    n_null_shuffle: int = 1000,
    n_inj_per_type: int = 400,
    n_veto_per_mode: int = 50,
    n_workers: int = 3,
    output_path: str = "results/controls_summary.json",
) -> Dict[str, Any]:
    """Execute the full Swarm-the-Nulls campaign and save exact metrics to JSON."""
    t0 = time.time()
    n_workers = max(1, min(n_workers, 3))

    def _chunk_tasks(base_seed: int, total: int, tag: str, chunks: int = 6) -> List[Tuple[int, int, str]]:
        q, r = divmod(total, chunks)
        tasks = []
        for i in range(chunks):
            cnt = q + (1 if i < r else 0)
            if cnt > 0:
                tasks.append((base_seed + i * 1009, cnt, tag))
        return tasks

    null_tasks = _chunk_tasks(10000, n_null_phase, "phase_scrambled", 6) + _chunk_tasks(
        20000, n_null_shuffle, "time_shuffled", 6
    )
    inj_types = ["sinusoid", "comb", "chirp", "pulse_train", "prime"]
    inj_tasks: List[Tuple[int, int, str]] = []
    for idx, stype in enumerate(inj_types):
        inj_tasks.extend(_chunk_tasks(30000 + idx * 10000, n_inj_per_type, stype, 6))

    veto_modes = ["localized", "monopole", "dipole", "hd"]
    veto_tasks: List[Tuple[int, int, str]] = []
    for idx, mode in enumerate(veto_modes):
        veto_tasks.extend(_chunk_tasks(90000 + idx * 5000, n_veto_per_mode, mode, 3))

    with mp.Pool(processes=n_workers) as pool:
        null_batches = pool.map(_run_null_batch, null_tasks)
        inj_batches = pool.map(_run_injection_batch, inj_tasks)
        veto_batches = pool.map(_run_spatial_veto_batch, veto_tasks)

    null_rows = [row for batch in null_batches for row in batch]
    inj_rows = [row for batch in inj_batches for row in batch]
    veto_rows = [row for batch in veto_batches for row in batch]

    # Compute empirical 99.0% (FPR=1%) and 99.5% (FPR=0.5%) and 99.9% (FPR=0.1%) null thresholds
    metrics = ["ls_max_chi2", "comb_max_chi2", "comb_min2_chi2", "chirp_max_chi2", "pulse_max_chi2", "prime_max_chi2"]
    null_stats: Dict[str, Dict[str, float]] = {}
    for m in metrics:
        vals = np.array([r[m] for r in null_rows], dtype=np.float64)
        null_stats[m] = {
            "mean": float(np.mean(vals)),
            "median": float(np.median(vals)),
            "p95": float(np.quantile(vals, 0.95)),
            "p99": float(np.quantile(vals, 0.99)),
            "p995": float(np.quantile(vals, 0.995)),
            "p999": float(np.quantile(vals, 0.999)),
            "max": float(np.max(vals)),
        }

    # Injection recovery (TPR at empirical 1% FPR and 0.1% FPR)
    primary_metric_for_type = {
        "sinusoid": "ls_max_chi2",
        "comb": "comb_min2_chi2",
        "chirp": "chirp_max_chi2",
        "pulse_train": "pulse_max_chi2",
        "prime": "prime_max_chi2",
    }
    injection_stats: Dict[str, Dict[str, float]] = {}
    for stype in inj_types:
        sub = [r for r in inj_rows if r["signal_type"] == stype]
        pm = primary_metric_for_type[stype]
        vals = np.array([r[pm] for r in sub], dtype=np.float64)
        th_1pct = null_stats[pm]["p99"]
        th_01pct = null_stats[pm]["p999"]
        # Also evaluate "any-detector" TPR at 1% FPR per detector
        any_det = np.array(
            [
                any(r[m] > null_stats[m]["p99"] for m in metrics)
                for r in sub
            ],
            dtype=bool,
        )
        injection_stats[stype] = {
            "n_trials": len(sub),
            "primary_metric": pm,
            "median_score": float(np.median(vals)),
            "tpr_at_1pct_fpr": float(np.mean(vals > th_1pct)),
            "tpr_at_01pct_fpr": float(np.mean(vals > th_01pct)),
            "any_detector_tpr_at_1pct": float(np.mean(any_det)),
        }

    # Detector C spatial veto metrics
    veto_stats: Dict[str, Dict[str, float]] = {}
    for mode in veto_modes:
        sub = [r for r in veto_rows if r["mode"] == mode]
        veto_stats[mode] = {
            "n_trials": len(sub),
            "veto_rate": float(np.mean([r["is_vetoed"] for r in sub])),
            "median_target_chi2": float(np.median([r["target_chi2"] for r in sub])),
            "median_hd_z": float(np.median([r["hd_zscore"] for r in sub])),
        }

    summary = {
        "elapsed_seconds": round(time.time() - t0, 2),
        "n_null_total": len(null_rows),
        "n_null_phase_scrambled": n_null_phase,
        "n_null_time_shuffled": n_null_shuffle,
        "n_injections_total": len(inj_rows),
        "n_veto_array_trials": len(veto_rows),
        "null_thresholds": null_stats,
        "injection_recovery": injection_stats,
        "spatial_veto_validation": veto_stats,
    }

    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    res = run_swarm_controls()
    print(json.dumps(res, indent=2))
