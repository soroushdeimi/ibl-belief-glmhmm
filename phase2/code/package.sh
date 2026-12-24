#!/bin/sh
# Build ../ML_Phase2_submission.zip from the files needed to reproduce the report.
set -e
cd "$(dirname "$0")/.."
name=ML_Phase2_submission; tmp=$(mktemp -d); out="$tmp/$name"
mkdir -p "$out/data" "$out/results" "$out/figures" "$out/report" "$out/code"
cp Phase2_Report.pdf README.md requirements.txt "$out"
cp code/*.py "$out/code"
cp ../phase1/data/bwm_trials.parquet "$out/data/dev_trials.parquet"
cp data/session_list.csv data/phase1_sessions.csv "$out/data"
cp results/*.csv results/*.json results/*.npz results/*.log "$out/results"
cp figures/*.pdf "$out/figures"
cp report/*.tex "$out/report"
rm -f "../$name.zip"
(cd "$tmp" && zip -qr "$name.zip" "$name")
mv "$tmp/$name.zip" ..
