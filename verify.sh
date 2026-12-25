#!/usr/bin/env bash
# One-command verification: data checksums, unit tests, claim checks, and (with --full) a complete
# re-run of the pipeline in a temporary copy of the repository, which must reproduce every committed
# file byte for byte. The working copy itself is never modified.
set -euo pipefail
cd "$(dirname "$0")"
command -v python > /dev/null || { echo "python not found: activate the virtual environment first" >&2; exit 1; }
[ -f data/raw/transfers.csv.gz ] || { echo "raw data missing: run  python src/download.py  first" >&2; exit 1; }
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1   # the tests need no plugins; unrelated installed ones can break pytest
echo "== raw data checksums";  (cd data/raw && sha256sum -c CHECKSUMS.txt)
[ -f data/processed/transfers_clean.csv.gz ] || { echo "== cleaned table"; python src/clean.py > /dev/null; }
(cd data/processed && sha256sum -c CHECKSUMS.txt)
echo "== unit tests";          python -m pytest -q tests
echo "== report claims";       python src/check_claims.py | tail -1
if [ "${1:-}" = "--full" ]; then
  echo "== determinism: re-running the whole pipeline in a temporary clone (~3 hours)"
  tmp=$(mktemp -d)
  trap 'rm -rf "$tmp"' EXIT
  git clone -q . "$tmp/repo"
  mkdir -p "$tmp/repo/data/raw" && cp data/raw/*.csv.gz data/raw/*.csv "$tmp/repo/data/raw/"
  (cd "$tmp/repo" && python src/clean.py > /dev/null && ./run_notebooks.sh > /dev/null 2>&1 && python src/report_numbers.py > /dev/null)
  changed=$(cd "$tmp/repo" && git status --short)
  if [ -z "$changed" ]; then
    echo "every committed file reproduced byte for byte"
  else
    echo "FILES CHANGED ON RE-RUN:"; echo "$changed"; exit 1
  fi
fi
