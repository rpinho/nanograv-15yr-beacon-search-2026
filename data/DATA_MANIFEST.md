# Data Manifest — NANOGrav 15-Year Data Set (v2.1.0)

Raw timing-residual tarballs (>50 MB) are excluded from this repository. All analyses run directly against the public NANOGrav 15-Year Data Set release hosted on Zenodo:

- **Dataset**: The NANOGrav 15-Year Data Set (`v2.1.0`)
- **Upstream Zenodo DOI**: `10.5281/zenodo.16051178`
- **Upstream URL**: `https://zenodo.org/records/16051178/files/NANOGrav15yr_PulsarTiming_v2.1.0.tar.gz?download=1`
- **Archive Filename**: `NANOGrav15yr_PulsarTiming_v2.1.0.tar.gz`
- **Exact Size**: `638,719,668` bytes
- **SHA-256**: `91476bf20d4c8baa9f5ad39c6e114b581478a5a7e269876489cafc8f62c5708f`

## Download & Extract

```bash
bash scripts/download_nanograv15yr.sh
```

This downloads the archive into `data/raw/`, verifies its SHA-256 checksum, and extracts it into `data/extracted/NANOGrav15yr_PulsarTiming_v2.1.0/`.

## Credit

Data credit: The NANOGrav Collaboration (Agazie et al. 2023, *ApJL*, 951, L9; Zenodo `10.5281/zenodo.16051178`).
