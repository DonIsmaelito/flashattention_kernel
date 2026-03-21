#!/usr/bin/env bash
# Run all estimation scripts and save reports.
# Usage: bash scripts/run_estimates.sh
#
# Produces:
#   reports/resource_estimate.txt    — FPGA resource breakdown
#   reports/resource_estimate.json   — machine-readable resource data
#   reports/latency_estimate.txt     — cycle-accurate latency model
#   reports/latency_250mhz.txt       — latency @ 250 MHz
#   reports/latency_200mhz.txt       — latency @ 200 MHz (fallback)

set -euo pipefail

REPO_TOP="$(cd "$(dirname "$0")/.." && pwd)"
REPORTS="${REPO_TOP}/reports"

mkdir -p "${REPORTS}"

echo "=== Resource Estimation ==="
python3 "${REPO_TOP}/scripts/estimate_resources.py" | tee "${REPORTS}/resource_estimate.txt"
python3 "${REPO_TOP}/scripts/estimate_resources.py" --json > "${REPORTS}/resource_estimate.json"

echo ""
echo "=== Latency Estimation (250 MHz) ==="
python3 "${REPO_TOP}/scripts/estimate_latency.py" --freq 250 | tee "${REPORTS}/latency_250mhz.txt"

echo ""
echo "=== Latency Estimation (200 MHz fallback) ==="
python3 "${REPO_TOP}/scripts/estimate_latency.py" --freq 200 | tee "${REPORTS}/latency_200mhz.txt"

echo ""
echo "=== Sequence Length Sweep ==="
for seq in 64 128 256 512; do
    echo "--- N=${seq} ---"
    python3 "${REPO_TOP}/scripts/estimate_latency.py" --freq 250 --seq "${seq}" 2>&1 \
        | grep -E "^(  Total:|  Compute:|  Transfer:|  Tokens/sec:)" || true
done | tee "${REPORTS}/latency_sweep.txt"

echo ""
echo "Reports saved to ${REPORTS}/"
ls -la "${REPORTS}/"
