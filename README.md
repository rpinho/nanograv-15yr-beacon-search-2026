# Blind Search for Artificial Timing Modulations in the NANOGrav 15-Year Millisecond Pulsar Data Set

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25159356.svg)](https://doi.org/10.5281/zenodo.25159356)

A pre-registered, blinded search for artificial narrowband, harmonic-comb, chirped, pulse-train, and prime-interval timing modulations across **67 millisecond pulsars** in the public [NANOGrav 15-Year Data Set (v2.1.0)](https://doi.org/10.5281/zenodo.16051178), using per-pulsar Gaussian Process (GP) red-noise whitening and cross-pulsar spatial-correlation vetoes (monopole clock, dipole ephemeris, and Hellings-Downs gravitational-wave backgrounds).

> **AI-Assistance & Review Disclosure**: Directed by Ricardo Pinho; analysis and independent blind `CLEAN_ROOM` refereeing performed by AI agents; numbers reproduced bit-for-bit from a fresh clone. Not externally peer-reviewed.

---

## Key Results

- **Sample**: **67 / 68** NANOGrav 15-year pulsars passing the pre-unblinding freeze cuts (`n_epochs >= 30`, `span_days >= 1000.0 d`; `PSR J0614-3329` excluded with `span = 881.5 d`).
- **Artificial technosignature detections**:
  - **Harmonic comb** (Detector A): **0 / 53** pulsars (`14 / 67` short-span pulsars notched out by overlapping annual notches; see [`GRIEF.md`](GRIEF.md)).
  - **Linear chirp, narrow-duty-cycle pulse train, and prime-interval beacon** (Detector B): **0 / 67** pulsars.
- **Calibrated 95% continuous narrowband amplitude upper limits** ($P \in [30\,\text{d},\,\min(T/2, 2500\,\text{d})]$, at empirical `p99.9` threshold $\chi^2_{\text{th}} = 22.4307$, $\lambda_{95} = 39.55$):
  - Best pulsar (`PSR J1909-3744`): **21.76 ns** (characteristic 54.2% threshold: **16.39 ns**)
  - 10th percentile: **78.89 ns** (characteristic: **59.41 ns**)
  - Median across 67 pulsars: **232.47 ns** (characteristic: **175.06 ns**)
  - 90th percentile: **1047.20 ns** (characteristic: **788.61 ns**)
- **Candidate audit (`p99.9` survivors of Detector C spatial veto)**:
  - `PSR J1923+2515` (`pulse_max_chi2 = 23.71`, $P = 68.21\,$d) — **REJECTED** (heavy-tail outliers, excess kurtosis `+7.12`, below 2,000-trial null max `24.79`).
  - `PSR J0437-4715` (`ls_max_chi2 = 34.15`, $P = 75.49\,$d) — **REJECTED** (non-stationary transient: first half $\Delta\chi^2 = 34.40$ vs second half $\Delta\chi^2 = 0.79$; collapses from `34.83` to `13.88` under Matérn-1/2 GP).
  - `PSR J1012+5307` (`ls_max_chi2 = 36.63` frozen / `37.65` refined, $P = 223.69\,$d, $A = 473.3\,\text{ns}$) — **Survives all internal grief tests** (achromatic across 858/1473 MHz, 15.5-yr phase-coherent across all 4 quarters, outlier-proof, survives 3 GP kernels with joint REML $\Delta\ln\mathcal{L} = +25.24$, spatially localized), **but rejected as a technosignature**: pure single sinusoid (`comb_min2_chi2 = 0.41`, `chirp_gain = -3.50`), within `0.45%` (`0.114` Fourier bins) of Venus's orbital period (`224.701 d`), absorbed by NANOGrav's 30-bin MAP red-noise realization (`avg_white_residual` $\chi^2 = 0.382$), and degenerate with a $\sim 0.06\,M_{\text{Moon}}$ circumbinary body or single-telescope GBT systematic. Requires independent EPTA DR2 / IPTA verification.

---

## Repository Structure

| Path | Description |
|---|---|
| [`FREEZE.md`](FREEZE.md) | Pre-unblinding analysis freeze (cuts, detectors, empirical `p99`/`p999` thresholds, decision rules) |
| [`ASSUMPTIONS.md`](ASSUMPTIONS.md) | 8 statistical/physical assumptions verified via `src/assumptions_check.py` |
| [`GRIEF.md`](GRIEF.md) | Adversarial self-refereeing of all 3 `p999` candidates and disclosed methodological limitations |
| [`REFEREE_R1.md`](REFEREE_R1.md) | Blind `CLEAN_ROOM` Round-1 referee report (5 minor items) |
| [`REFEREE_R2.md`](REFEREE_R2.md) | Blind `CLEAN_ROOM` Round-2 sign-off (`VERDICT: ACCEPT`, 17/17 tests passing) |
| [`LAUNCH_FACTS.md`](LAUNCH_FACTS.md) | Verified summary of all public numbers, caveats, and verification receipts |
| [`src/`](src/) | Detectors (`detectors.py`), simulator (`simulation.py`), NANOGrav parser (`io.py`), control suite (`controls.py`), frozen pipeline (`pipeline.py`), grief diagnostics (`grief_diagnostics.py`), assumptions check (`assumptions_check.py`) |
| [`tests/`](tests/) | Unit and regression test suite (`17` pytest tests) |
| [`results/`](results/) | Exact JSON receipts (`assumptions_verification.json`, `controls_summary.json`, `unblinded_results.json`, `grief_diagnostics.json`) |
| [`data/DATA_MANIFEST.md`](data/DATA_MANIFEST.md) | Upstream NANOGrav 15-yr v2.1.0 Zenodo DOI, exact byte size, and SHA-256 checksum |
| [`scripts/download_nanograv15yr.sh`](scripts/download_nanograv15yr.sh) | Script to fetch, checksum-verify, and extract the NANOGrav 15-yr v2.1.0 archive |

---

## Reproduction

```bash
python3 -m venv .venv
.venv/bin/pip install numpy scipy pytest

# 1. Run unit & regression test suite (17/17 passing, no raw data needed)
.venv/bin/pytest -v

# 2. Download and verify the NANOGrav 15-Year Data Set v2.1.0 (638.7 MB)
bash scripts/download_nanograv15yr.sh

# 3. Reproduce unblinded results and grief diagnostics bit-for-bit
.venv/bin/python -m src.pipeline --unblind
.venv/bin/python -m src.grief_diagnostics
```

---

## Credits, Citation & License

- **Zenodo Archive (Permanent DOI)**: [`10.5281/zenodo.25159356`](https://doi.org/10.5281/zenodo.25159356) (Concept DOI: [`10.5281/zenodo.25159355`](https://doi.org/10.5281/zenodo.25159355)).
- **Citation**: Pinho, R. (2026). *Blind Search for Artificial Timing Modulations in the NANOGrav 15-Year Millisecond Pulsar Data Set* (v1.0.0). Zenodo. https://doi.org/10.5281/zenodo.25159356
- **Upstream Data**: The NANOGrav Collaboration (Agazie et al. 2023, *ApJL*, 951, L9; Zenodo DOI `10.5281/zenodo.16051178`).
- **Author**: Ricardo Pinho ([ORCID: 0009-0006-2744-2599](https://orcid.org/0009-0006-2744-2599)).
- **License**: Code under MIT License; documentation and result artifacts under CC-BY-4.0 (see [`LICENSE`](LICENSE)).
