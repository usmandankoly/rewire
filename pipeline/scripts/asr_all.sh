#!/usr/bin/env bash
# asr_all.sh — run asr_acquire.py across every screened *_INCLUDE.xlsx.
#
# Each country's run is internally concurrent (asr_acquire --concurrency);
# countries are processed one after another so you get a clean per-country
# manifest and can stop/resume at any boundary. Re-running is safe: settled
# videos (ok/none) are skipped, only 'failed' ones are retried.
#
# Usage:
#   source ~/.apify_token                 # exports APIFY_TOKEN
#   ./asr_all.sh                          # DRY-RUN: total cost across all countries, spends nothing
#   ./asr_all.sh --go                     # actually acquire, all countries
#   ./asr_all.sh --go --concurrency 8     # pass-through tuning
#   INCLUDE_DIR=prepared ./asr_all.sh     # where the *_INCLUDE.xlsx live (default: .)
#
set -uo pipefail

INCLUDE_DIR="${INCLUDE_DIR:-.}"
GO=0
EXTRA=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --go) GO=1; shift ;;
    *)    EXTRA+=("$1"); shift ;;   # forwarded to asr_acquire.py (e.g. --concurrency 8)
  esac
done

if [[ -z "${APIFY_TOKEN:-}" ]]; then
  echo "FATAL: APIFY_TOKEN not set. Run: source ~/.apify_token" >&2
  exit 1
fi

shopt -s nullglob
files=("$INCLUDE_DIR"/*_INCLUDE.xlsx)
if [[ ${#files[@]} -eq 0 ]]; then
  echo "No *_INCLUDE.xlsx found in $INCLUDE_DIR" >&2
  exit 1
fi

echo "Found ${#files[@]} INCLUDE files in $INCLUDE_DIR"
[[ $GO -eq 0 ]] && echo ">>> DRY-RUN (no runs started, nothing charged). Add --go to acquire. <<<"
echo

for f in "${files[@]}"; do
  base="$(basename "$f")"
  country="${base%_INCLUDE.xlsx}"
  echo "=================================================================="
  echo ">> $country   ($base)"
  if [[ $GO -eq 1 ]]; then
    python3 asr_acquire.py --include "$f" --country "$country" "${EXTRA[@]}" \
      || echo "!! $country exited non-zero — continuing to next country"
  else
    python3 asr_acquire.py --include "$f" --country "$country" --dry-run "${EXTRA[@]}" \
      || echo "!! $country dry-run exited non-zero — continuing"
  fi
  echo
done

echo "All countries processed."
[[ $GO -eq 0 ]] && echo "This was a dry-run. Re-run with --go to actually acquire transcripts."
