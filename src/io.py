"""Read-only parser for NANOGrav 15-year narrowband epoch-averaged timing residuals and .par files."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .detectors import sky_unit_vector

# J2000 mean obliquity of the ecliptic (IAU 2000, degrees -> radians)
OBLIQUITY_J2000_RAD = math.radians(23.43929111111111)


@dataclass(frozen=True)
class PulsarDataset:
    """Loaded timing residuals and .par metadata for one millisecond pulsar."""

    name: str
    t_days: np.ndarray  # MJD (days), strictly increasing
    y_sec: np.ndarray  # Post-fit timing residual (seconds)
    sigma_sec: np.ndarray  # Uncertainty (seconds)
    sky_vec: np.ndarray  # J2000 equatorial 3D unit vector
    binary_pb_days: Optional[float]  # Binary orbital period (days) if binary, else None
    f0_hz: Optional[float]
    dm: Optional[float]
    res_path: str
    par_path: str


def _parse_sexagesimal_hours(s: str) -> float:
    parts = s.strip().split(":")
    h = float(parts[0])
    m = float(parts[1]) if len(parts) > 1 else 0.0
    sec = float(parts[2]) if len(parts) > 2 else 0.0
    return math.radians(15.0 * (h + m / 60.0 + sec / 3600.0))


def _parse_sexagesimal_deg(s: str) -> float:
    s = s.strip()
    sign = -1.0 if s.startswith("-") else 1.0
    s_abs = s.lstrip("+-")
    parts = s_abs.split(":")
    d = float(parts[0])
    m = float(parts[1]) if len(parts) > 1 else 0.0
    sec = float(parts[2]) if len(parts) > 2 else 0.0
    return math.radians(sign * (d + m / 60.0 + sec / 3600.0))


def ecliptic_to_equatorial_vec(elong_deg: float, elat_deg: float) -> np.ndarray:
    """Convert J2000 ecliptic (ELONG, ELAT) in degrees to equatorial J2000 unit vector."""
    lam = math.radians(elong_deg)
    bet = math.radians(elat_deg)
    x_e = math.cos(bet) * math.cos(lam)
    y_e = math.cos(bet) * math.sin(lam)
    z_e = math.sin(bet)
    ce = math.cos(OBLIQUITY_J2000_RAD)
    se = math.sin(OBLIQUITY_J2000_RAD)
    vec = np.array([x_e, y_e * ce - z_e * se, y_e * se + z_e * ce], dtype=np.float64)
    return vec / np.linalg.norm(vec)


def parse_par_file(par_path: Path) -> Dict[str, object]:
    """Parse key timing-model parameters (PSRJ, sky coordinates, PB, F0, DM) from a .par file."""
    meta: Dict[str, object] = {
        "name": par_path.stem.split("_")[0],
        "raj": None,
        "decj": None,
        "elong": None,
        "elat": None,
        "pb_days": None,
        "f0_hz": None,
        "dm": None,
    }
    for raw_line in par_path.read_text(errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("C "):
            continue
        toks = line.split()
        if len(toks) < 2:
            continue
        key, val = toks[0].upper(), toks[1]
        if key in ("PSRJ", "PSR"):
            meta["name"] = val
        elif key == "RAJ":
            meta["raj"] = val
        elif key == "DECJ":
            meta["decj"] = val
        elif key in ("ELONG", "LAMBDA"):
            meta["elong"] = float(val.replace("D", "E"))
        elif key in ("ELAT", "BETA"):
            meta["elat"] = float(val.replace("D", "E"))
        elif key == "PB":
            meta["pb_days"] = float(val.replace("D", "E"))
        elif key == "F0":
            meta["f0_hz"] = float(val.replace("D", "E"))
        elif key == "DM":
            meta["dm"] = float(val.replace("D", "E"))

    if meta["raj"] is not None and meta["decj"] is not None:
        ra_rad = _parse_sexagesimal_hours(str(meta["raj"]))
        dec_rad = _parse_sexagesimal_deg(str(meta["decj"]))
        sky_vec = sky_unit_vector(ra_rad, dec_rad)
    elif meta["elong"] is not None and meta["elat"] is not None:
        sky_vec = ecliptic_to_equatorial_vec(float(meta["elong"]), float(meta["elat"]))
    else:
        raise ValueError(f"Could not find RAJ/DECJ or ELONG/ELAT in {par_path}")

    meta["sky_vec"] = sky_vec
    return meta


def parse_residual_file(
    res_path: Path,
    col_mjd: int = 0,
    col_res: int = 2,
    col_err: int = 3,
    auto_detect_columns: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse NANOGrav 15-yr ASCII residual table into (mjd, residual_sec, uncertainty_sec).

    Auto-detects column layout from the header comment line when present:
    e.g., `# MJD freq(MHz) res(us) err(us) ...` vs `# MJD res(s) err(s) ...`.
    Always converts residuals and errors to seconds.
    """
    unit_scale = 1.0
    lines = res_path.read_text(errors="replace").splitlines()
    if auto_detect_columns:
        for line in lines[:15]:
            s = line.strip()
            if not s.startswith("#"):
                continue
            low = s.lstrip("#").strip().lower()
            cols = low.split()
            if any("mjd" in c for c in cols) and any("res" in c for c in cols):
                col_mjd = next(i for i, c in enumerate(cols) if "mjd" in c)
                # Prefer un-whitened residual column (not 'white')
                res_candidates = [i for i, c in enumerate(cols) if "res" in c and "white" not in c and "err" not in c]
                if not res_candidates:
                    res_candidates = [i for i, c in enumerate(cols) if "res" in c and "err" not in c]
                if res_candidates:
                    col_res = res_candidates[0]
                err_candidates = [
                    i for i, c in enumerate(cols)
                    if ("err" in c or "unc" in c or "sigma" in c) and "white" not in c
                ]
                if err_candidates:
                    col_err = err_candidates[0]
                if "(us)" in low or "usec" in low or "microsec" in low:
                    unit_scale = 1e-6
                break

    mjd_list: List[float] = []
    res_list: List[float] = []
    err_list: List[float] = []
    need_cols = max(col_mjd, col_res, col_err) + 1

    for line in lines:
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        toks = s.split()
        if len(toks) < need_cols:
            continue
        try:
            m = float(toks[col_mjd])
            r = float(toks[col_res]) * unit_scale
            e = float(toks[col_err]) * unit_scale
        except ValueError:
            continue
        if np.isfinite(m) and np.isfinite(r) and np.isfinite(e) and e > 0:
            mjd_list.append(m)
            res_list.append(r)
            err_list.append(e)

    if len(mjd_list) == 0:
        raise ValueError(f"No valid timing residuals parsed from {res_path}")

    t = np.array(mjd_list, dtype=np.float64)
    y = np.array(res_list, dtype=np.float64)
    sig = np.array(err_list, dtype=np.float64)
    order = np.argsort(t)
    t, y, sig = t[order], y[order], sig[order]

    # Collapse any duplicate MJD epochs (inverse-variance weighted average)
    uniq_t, inv = np.unique(np.round(t, decimals=4), return_inverse=True)
    if len(uniq_t) < len(t):
        t_out = np.zeros(len(uniq_t), dtype=np.float64)
        y_out = np.zeros(len(uniq_t), dtype=np.float64)
        s_out = np.zeros(len(uniq_t), dtype=np.float64)
        w = 1.0 / (sig * sig)
        for k in range(len(uniq_t)):
            mask = inv == k
            wk = w[mask]
            wsum = float(np.sum(wk))
            t_out[k] = float(np.sum(wk * t[mask]) / wsum)
            y_out[k] = float(np.sum(wk * y[mask]) / wsum)
            s_out[k] = float(1.0 / np.sqrt(wsum))
        return t_out, y_out, s_out

    return t, y, sig


def load_nanograv15_dataset(
    extract_root: Path,
    min_epochs: int = 30,
    min_span_days: float = 1000.0,
) -> Tuple[List[PulsarDataset], List[Dict[str, object]]]:
    """Load all NANOGrav 15-yr narrowband epoch-averaged pulsars passing frozen sample cuts.

    Returns (included_pulsars, excluded_log).
    """
    res_dir_candidates = list(extract_root.rglob("narrowband/residuals")) + [
        p for p in extract_root.rglob("residuals") if p.is_dir()
    ]
    par_dir_candidates = list(extract_root.rglob("narrowband/par"))
    if not res_dir_candidates or not par_dir_candidates:
        raise FileNotFoundError(f"Could not locate residuals and narrowband/par under {extract_root}")
    res_dir = res_dir_candidates[0]
    par_dir = par_dir_candidates[0]

    # Prefer epoch-averaged un-whitened narrowband residuals (*.avg.res)
    res_files = sorted(res_dir.glob("*avg*.res"))
    if not res_files:
        res_files = sorted(res_dir.glob("*.res"))

    par_map: Dict[str, Path] = {}
    for pf in sorted(par_dir.glob("*.par")):
        # Prefer standard T2/PINT .par (avoid _dmx or backup variants if multiple exist)
        psr_key = pf.name.split("_")[0]
        if psr_key not in par_map or "vgl" in pf.name or "PINT" in pf.name:
            par_map[psr_key] = pf

    included: List[PulsarDataset] = []
    excluded: List[Dict[str, object]] = []

    for rf in res_files:
        psr_key = rf.name.split("_")[0]
        if psr_key not in par_map:
            excluded.append({"pulsar": psr_key, "reason": "missing_par_file", "res_file": str(rf)})
            continue
        par_meta = parse_par_file(par_map[psr_key])
        t, y, sig = parse_residual_file(rf)
        span = float(np.max(t) - np.min(t)) if len(t) > 1 else 0.0
        if len(t) < min_epochs:
            excluded.append({"pulsar": str(par_meta["name"]), "reason": f"n_epochs<{min_epochs} ({len(t)})"})
            continue
        if span < min_span_days:
            excluded.append({"pulsar": str(par_meta["name"]), "reason": f"span<{min_span_days} ({span:.1f}d)"})
            continue
        included.append(
            PulsarDataset(
                name=str(par_meta["name"]),
                t_days=t,
                y_sec=y,
                sigma_sec=sig,
                sky_vec=np.asarray(par_meta["sky_vec"], dtype=np.float64),
                binary_pb_days=par_meta["pb_days"],  # type: ignore[arg-type]
                f0_hz=par_meta["f0_hz"],  # type: ignore[arg-type]
                dm=par_meta["dm"],  # type: ignore[arg-type]
                res_path=str(rf),
                par_path=str(par_map[psr_key]),
            )
        )

    included.sort(key=lambda p: p.name)
    return included, excluded
