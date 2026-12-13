#!/usr/bin/env bash
set -euo pipefail

URL="https://zenodo.org/records/16051178/files/NANOGrav15yr_PulsarTiming_v2.1.0.tar.gz?download=1"
EXPECTED_SHA256="91476bf20d4c8baa9f5ad39c6e114b581478a5a7e269876489cafc8f62c5708f"

mkdir -p data/raw data/extracted
ARCHIVE="data/raw/NANOGrav15yr_PulsarTiming_v2.1.0.tar.gz"

if [[ ! -f "$ARCHIVE" ]]; then
  echo "Downloading NANOGrav 15-Year Data Set v2.1.0 (638.7 MB)..."
  curl -L --fail --progress-bar "$URL" -o "$ARCHIVE"
fi

echo "Verifying SHA-256 checksum..."
if command -v shasum >/dev/null 2>&1; then
  ACTUAL_SHA256="$(shasum -a 256 "$ARCHIVE" | awk '{print $1}')"
else
  ACTUAL_SHA256="$(sha256sum "$ARCHIVE" | awk '{print $1}')"
fi

if [[ "$ACTUAL_SHA256" != "$EXPECTED_SHA256" ]]; then
  echo "ERROR: SHA-256 mismatch! Expected $EXPECTED_SHA256, got $ACTUAL_SHA256" >&2
  exit 1
fi

echo "Checksum verified. Extracting into data/extracted/..."
tar -xzf "$ARCHIVE" -C data/extracted/
echo "Done."
