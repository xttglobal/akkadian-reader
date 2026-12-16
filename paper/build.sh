#!/bin/sh
# Build paper/paper.pdf from paper/paper.tex and the computed results.
#   1. examples.py draws the example passages; render.py fills every number and table into build/paper.tex;
#   2. Tectonic (a self-contained XeLaTeX that fetches the packages and the Charis SIL font it needs)
#      makes the PDF. Set TECTONIC if the binary is not on PATH.
# Needs: python with numpy, and Tectonic 0.17 (https://tectonic-typesetting.github.io).
set -eu
cd "$(dirname "$0")"
# The PDF's date is the paper's date, in XTT's time zone, so the build is the same wherever it runs.
export TZ=Asia/Dubai SOURCE_DATE_EPOCH=${SOURCE_DATE_EPOCH:-1797364800}
PY=${PYTHON:-python3}
mkdir -p experiments/out build
"$PY" experiments/examples.py > experiments/out/examples.json
"$PY" render.py
"${TECTONIC:-tectonic}" --keep-logs --outdir build build/paper.tex >/dev/null
cp build/paper.pdf paper.pdf
grep -E 'Missing character|undefined' build/paper.log && exit 1 || true
pdfinfo paper.pdf 2>/dev/null | grep -E '^Pages' || true
