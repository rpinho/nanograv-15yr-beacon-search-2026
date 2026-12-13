"""Frozen end-to-end blind analysis pipeline for NANOGrav 15-yr pulsar timing residuals.

Refuses to score real data unless --unblind is explicitly passed AND FREEZE.md + controls_summary.json exist.
100% deterministic for exact fresh-clone reproducibility.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy import optimize, stats

from .detectors import (
    GPNoiseModel,
    detector_a_gp_ls_comb,
    detector_b_chirp_pulsetrain_prime,
    detector_c_spatial_veto,
    fit_gp_noise_model,
    gls_sinusoid_batch,
)
from .io import PulsarDataset, load_nanograv15_dataset


def _git_head_sha() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
        return out.decode().strip()
    except Exception:
        return "UNKNOWN"


def _solve_ncx2_lambda(chi2_thresh: float, detection_prob: float = 0.95) -> float:
    """Solve for noncentrality parameter lambda such that P(chi2_2(lambda) > chi2_thresh) == detection_prob."""
    if not (0.0 < detection_prob < 1.0):
        raise ValueError("detection_prob must be in (0, 1).")
    return float(
        optimize.brentq(
            lambda nc: float(stats.ncx2.sf(chi2_thresh, df=2, nc=nc)) - detection_prob,
            1e-6,
            max(200.0, 10.0 * chi2_thresh),
            xtol=1e-10,
        )
    )


def _compute_sinusoid_limits_ns(
    gp: GPNoiseModel,
    freqs_cpd: np.ndarray,
    clean_mask: np.ndarray,
    chi2_thresh: float,
) -> tuple[float, float]:
    """Compute band-averaged continuous sinusoid sensitivity limits in nanoseconds.

    For a sinusoid of amplitude A at frequency f, the expected GLS noncentrality parameter
    averaged over phase is lambda = A^2 * I_A, where I_A = 0.5 * (a + b).
    Returns:
      - char54_ns: characteristic (~54.2% detection probability) threshold where lambda = chi2_thresh
      - ul95_ns: calibrated 95% detection-probability upper limit where P(chi2_2(lambda_95) > chi2_thresh) = 0.95
    """
    clean_freqs = freqs_cpd[clean_mask]
    _, _, _, a, b, _ = gls_sinusoid_batch(gp, clean_freqs)
    info_amp = 0.5 * (a + b)
    med_info = float(np.median(info_amp[info_amp > 0]))
    if med_info <= 0:
        return float("nan"), float("nan")
    lam_95 = _solve_ncx2_lambda(chi2_thresh, detection_prob=0.95)
    char54_ns = float(np.sqrt(chi2_thresh / med_info)) * 1e9
    ul95_ns = float(np.sqrt(lam_95 / med_info)) * 1e9
    return char54_ns, ul95_ns


def run_unblinded_pipeline(
    data_root: Path,
    controls_path: Path,
    freeze_path: Path,
    output_path: Path,
    min_epochs: int = 30,
    min_span_days: float = 1000.0,
) -> Dict[str, Any]:
    if not freeze_path.exists():
        raise RuntimeError(f"Refusing to unblind: {freeze_path} does not exist.")
    if not controls_path.exists():
        raise RuntimeError(f"Refusing to unblind: {controls_path} does not exist.")

    controls = json.loads(controls_path.read_text())
    null_th = controls["null_thresholds"]

    pulsars, excluded = load_nanograv15_dataset(
        data_root,
        min_epochs=min_epochs,
        min_span_days=min_span_days,
    )
    if len(pulsars) < 10:
        raise RuntimeError(f"Too few pulsars loaded ({len(pulsars)}); check data extraction under {data_root}.")

    gps: Dict[str, GPNoiseModel] = {}
    sky_vecs: Dict[str, np.ndarray] = {}
    psr_rows: List[Dict[str, Any]] = []

    metrics_to_gate = [
        "ls_max_chi2",
        "comb_min2_chi2",
        "chirp_max_chi2",
        "pulse_max_chi2",
        "prime_max_chi2",
    ]

    for psr in pulsars:
        gp = fit_gp_noise_model(psr.t_days, psr.y_sec, psr.sigma_sec)
        gps[psr.name] = gp
        sky_vecs[psr.name] = psr.sky_vec

        res_a = detector_a_gp_ls_comb(gp, binary_pb_days=psr.binary_pb_days)
        res_b = detector_b_chirp_pulsetrain_prime(
            gp,
            binary_pb_days=psr.binary_pb_days,
            stationary_ls_max=res_a.ls_max_chi2,
        )
        char54_ns, ul95_ns = _compute_sinusoid_limits_ns(
            gp,
            res_a.freqs_cpd,
            res_a.clean_mask,
            chi2_thresh=float(null_th["ls_max_chi2"]["p999"]),
        )

        scores = {
            "ls_max_chi2": res_a.ls_max_chi2,
            "comb_max_chi2": res_a.comb_max_chi2,
            "comb_min2_chi2": res_a.comb_min2_chi2,
            "chirp_max_chi2": res_b.chirp_max_chi2,
            "chirp_gain": res_b.chirp_gain_over_stationary,
            "pulse_max_chi2": res_b.pulse_max_chi2,
            "prime_max_chi2": res_b.prime_max_chi2,
        }
        p99_flags = [m for m in metrics_to_gate if scores[m] > float(null_th[m]["p99"])]
        p999_flags = [m for m in metrics_to_gate if scores[m] > float(null_th[m]["p999"])]

        psr_rows.append(
            {
                "pulsar": psr.name,
                "n_epochs": int(len(psr.t_days)),
                "span_days": float(gp.span_days),
                "binary_pb_days": psr.binary_pb_days,
                "gp_efac": gp.efac,
                "gp_equad_ns": gp.equad * 1e9,
                "gp_amp_red_ns": gp.amp_red * 1e9,
                "gp_tau_red_days": gp.tau_red,
                "ls_max_chi2": res_a.ls_max_chi2,
                "ls_best_freq_cpd": res_a.ls_best_freq_cpd,
                "ls_best_period_days": float(1.0 / res_a.ls_best_freq_cpd),
                "comb_max_chi2": res_a.comb_max_chi2,
                "comb_min2_chi2": res_a.comb_min2_chi2,
                "comb_best_f0_cpd": res_a.comb_best_f0_cpd,
                "chirp_max_chi2": res_b.chirp_max_chi2,
                "chirp_best_f0_cpd": res_b.chirp_best_f0_cpd,
                "chirp_best_fdot_cpd2": res_b.chirp_best_fdot_cpd2,
                "chirp_gain": res_b.chirp_gain_over_stationary,
                "pulse_max_chi2": res_b.pulse_max_chi2,
                "pulse_best_period_days": res_b.pulse_best_period_days,
                "pulse_best_duty": res_b.pulse_best_duty,
                "prime_max_chi2": res_b.prime_max_chi2,
                "prime_best_dt0_days": res_b.prime_best_dt0_days,
                "sinusoid_ul999_ns": char54_ns,
                "sinusoid_char54_ns": char54_ns,
                "sinusoid_ul95_ns": ul95_ns,
                "p99_flags": p99_flags,
                "p999_flags": p999_flags,
            }
        )

    # Run Detector C spatial veto on ALL pulsars with any p99_flag OR top-5 by ls_max_chi2
    top5_ls = {r["pulsar"] for r in sorted(psr_rows, key=lambda x: x["ls_max_chi2"], reverse=True)[:5]}
    veto_reports: List[Dict[str, Any]] = []
    surviving_p999_candidates: List[Dict[str, Any]] = []

    for row in psr_rows:
        if row["p99_flags"] or row["pulsar"] in top5_ls:
            # Choose frequency to test in Detector C (if chirp triggered p999 without ls, test chirp f0,fdot)
            test_f = float(row["ls_best_freq_cpd"])
            test_fdot = 0.0
            if "chirp_max_chi2" in row["p999_flags"] and "ls_max_chi2" not in row["p999_flags"]:
                test_f = float(row["chirp_best_f0_cpd"])
                test_fdot = float(row["chirp_best_fdot_cpd2"])
            elif "pulse_max_chi2" in row["p999_flags"] and "ls_max_chi2" not in row["p999_flags"]:
                test_f = float(1.0 / row["pulse_best_period_days"])

            vc = detector_c_spatial_veto(
                target_pulsar=row["pulsar"],
                freq_cpd=test_f,
                gps_by_pulsar=gps,
                sky_vecs_by_pulsar=sky_vecs,
                fdot_cpd2=test_fdot,
            )
            v_dict = {
                "pulsar": row["pulsar"],
                "tested_freq_cpd": test_f,
                "tested_fdot_cpd2": test_fdot,
                "p99_flags": row["p99_flags"],
                "p999_flags": row["p999_flags"],
                "target_chi2": vc.target_chi2,
                "other_excess_frac": vc.other_excess_frac,
                "monopole_chi2": vc.monopole_chi2,
                "monopole_pval": vc.monopole_pval,
                "monopole_alignment": vc.monopole_alignment,
                "dipole_chi2": vc.dipole_chi2,
                "dipole_pval": vc.dipole_pval,
                "hd_zscore": vc.hd_zscore,
                "is_vetoed_common_mode": vc.is_vetoed_common_mode,
                "veto_reasons": list(vc.veto_reasons),
            }
            veto_reports.append(v_dict)
            if row["p999_flags"] and not vc.is_vetoed_common_mode:
                surviving_p999_candidates.append(v_dict)

    char54_vals = np.array([r["sinusoid_char54_ns"] for r in psr_rows], dtype=np.float64)
    ul95_vals = np.array([r["sinusoid_ul95_ns"] for r in psr_rows], dtype=np.float64)
    comb_notched_out = [r["pulsar"] for r in psr_rows if r["comb_max_chi2"] == 0.0]
    summary = {
        "git_sha": _git_head_sha(),
        "freeze_md_sha256": hashlib.sha256(freeze_path.read_bytes()).hexdigest(),
        "n_pulsars_included": len(psr_rows),
        "n_pulsars_excluded": len(excluded),
        "n_comb_evaluated": len(psr_rows) - len(comb_notched_out),
        "n_comb_notched_out": len(comb_notched_out),
        "comb_notched_out_pulsars": comb_notched_out,
        "excluded_pulsars": excluded,
        "null_thresholds_used": {m: null_th[m] for m in metrics_to_gate},
        "array_max_scores": {
            m: {
                "max_value": float(max(r[m] for r in psr_rows)),
                "pulsar": max(psr_rows, key=lambda x: x[m])["pulsar"],
            }
            for m in metrics_to_gate
        },
        "n_p99_flagged_pulsars": int(sum(1 for r in psr_rows if r["p99_flags"])),
        "n_p999_flagged_pulsars": int(sum(1 for r in psr_rows if r["p999_flags"])),
        "n_surviving_p999_after_spatial_veto": len(surviving_p999_candidates),
        "surviving_p999_candidates": surviving_p999_candidates,
        "sinusoid_upper_limits_ns": {
            "best_ns": float(np.nanmin(char54_vals)),
            "best_pulsar": psr_rows[int(np.nanargmin(char54_vals))]["pulsar"],
            "median_ns": float(np.nanmedian(char54_vals)),
            "p10_ns": float(np.nanquantile(char54_vals, 0.10)),
            "p90_ns": float(np.nanquantile(char54_vals, 0.90)),
            "note": "Characteristic ~54.2% detection-probability threshold at p99.9 (lambda = chi2_thresh).",
        },
        "sinusoid_ul95_ns": {
            "best_ns": float(np.nanmin(ul95_vals)),
            "best_pulsar": psr_rows[int(np.nanargmin(ul95_vals))]["pulsar"],
            "median_ns": float(np.nanmedian(ul95_vals)),
            "p10_ns": float(np.nanquantile(ul95_vals, 0.10)),
            "p90_ns": float(np.nanquantile(ul95_vals, 0.90)),
            "scale_vs_char54": float(ul95_vals[0] / char54_vals[0]),
            "note": "Calibrated 95% detection-probability upper limit at p99.9 (P(chi2_2(lambda_95) > 22.4307) = 0.95).",
        },
        "spatial_veto_reports": veto_reports,
        "per_pulsar_results": psr_rows,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Frozen NANOGrav 15-yr technosignature modulation search.")
    parser.add_argument("--data-root", type=Path, default=Path("data/extracted"))
    parser.add_argument("--controls", type=Path, default=Path("results/controls_summary.json"))
    parser.add_argument("--freeze", type=Path, default=Path("FREEZE.md"))
    parser.add_argument("--output", type=Path, default=Path("results/unblinded_results.json"))
    parser.add_argument("--unblind", action="store_true", help="Explicitly authorize scoring real NANOGrav data.")
    args = parser.parse_args()

    if not args.unblind:
        raise SystemExit("BLINDED GUARD: Pass --unblind ONLY after FREEZE.md is committed and controls pass.")

    res = run_unblinded_pipeline(
        data_root=args.data_root,
        controls_path=args.controls,
        freeze_path=args.freeze,
        output_path=args.output,
    )
    print(
        json.dumps(
            {
                "n_pulsars_included": res["n_pulsars_included"],
                "n_p99_flagged": res["n_p99_flagged_pulsars"],
                "n_p999_flagged": res["n_p999_flagged_pulsars"],
                "n_surviving_p999_after_veto": res["n_surviving_p999_after_spatial_veto"],
                "array_max_scores": res["array_max_scores"],
                "sinusoid_upper_limits_ns": res["sinusoid_upper_limits_ns"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
