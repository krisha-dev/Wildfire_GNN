#!/bin/bash
# Runs streams A and B at the same time, then merges into era5_daily.nc.
# Usage (project folder, .venv created):  bash scripts/run_parallel_download.sh
cd "$(dirname "$0")/.."
PY=.venv/bin/python
$PY scripts/cds_download_hourly.py --stream A > era5_stream_A.log 2>&1 &
$PY scripts/cds_download_hourly.py --stream B > era5_stream_B.log 2>&1 &
wait
$PY scripts/cds_download_hourly.py --merge-only > era5_merge.log 2>&1
