"""Unit tests for NANOGrav 15-yr .par and residual ASCII parsers."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.io import ecliptic_to_equatorial_vec, parse_par_file, parse_residual_file


def test_parse_par_equatorial_and_binary(tmp_path: Path):
    par = tmp_path / "J1713+0747_test.par"
    par.write_text(
        """PSRJ J1713+0747
RAJ 17:13:49.533
DECJ +07:47:37.49
F0 218.8118404
DM 15.9915
PB 67.82512987
"""
    )
    meta = parse_par_file(par)
    assert meta["name"] == "J1713+0747"
    assert np.isclose(float(meta["pb_days"]), 67.82512987)
    vec = np.asarray(meta["sky_vec"])
    assert np.isclose(np.linalg.norm(vec), 1.0)
    assert vec[2] > 0  # Positive declination


def test_parse_par_ecliptic_conversion(tmp_path: Path):
    par = tmp_path / "J1909-3744_test.par"
    par.write_text(
        """PSRJ J1909-3744
ELONG 284.22086
ELAT -15.1555
F0 339.315687
"""
    )
    meta = parse_par_file(par)
    assert meta["name"] == "J1909-3744"
    assert meta["pb_days"] is None
    vec = np.asarray(meta["sky_vec"])
    assert np.isclose(np.linalg.norm(vec), 1.0)
    # Vernal equinox (ELONG=0, ELAT=0) must map to (1, 0, 0)
    v0 = ecliptic_to_equatorial_vec(0.0, 0.0)
    assert np.allclose(v0, [1.0, 0.0, 0.0], atol=1e-12)


def test_parse_residual_file_units_and_duplicate_collapse(tmp_path: Path):
    res = tmp_path / "J0000+0000.avg.res"
    res.write_text(
        """# J0000+0000_NG15yr_nb.avg.res
# Narrowband epoch-averaged post-fit residuals (un-whitened and whitened)
# avg_MJD avg_frequency(MHz) avg_residual(us) avg_white_residual(us) avg_uncertainty(us)
55000.1000 1400.0 1.0 0.9 0.5
55000.1000 1400.0 3.0 2.8 0.5
55030.2000 1400.0 -2.0 -1.9 0.4
"""
    )
    t, y, sig = parse_residual_file(res)
    assert len(t) == 2
    assert np.isclose(y[0], 2.0e-6)
    assert np.isclose(sig[0], 0.5e-6 / np.sqrt(2.0))
    assert np.isclose(y[1], -2.0e-6)
    assert np.isclose(sig[1], 0.4e-6)


def test_parse_residual_file_4col_no_red_noise(tmp_path: Path):
    """Regression test: NANOGrav pulsars without red noise have 4-column avg.res files (no white column)."""
    res = tmp_path / "J1923+2515_NG15yr_nb.avg.res"
    res.write_text(
        """# J1923+2515_NG15yr_nb.avg.res
# Narrowband epoch-averaged post-fit residuals (no red noise)
# avg_MJD avg_frequency(MHz) avg_residual(us) avg_uncertainty(us)
55791.1123 432.88 0.50 1.25
55820.4411 1400.12 -1.20 0.80
"""
    )
    t, y, sig = parse_residual_file(res)
    assert len(t) == 2
    assert np.isclose(y[0], 0.50e-6)
    assert np.isclose(sig[0], 1.25e-6)
    assert np.isclose(y[1], -1.20e-6)
    assert np.isclose(sig[1], 0.80e-6)
