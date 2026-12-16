#!/usr/bin/env bash
# End-to-end demo: build, make histories, analyze each, run synthetic CV. Output goes to <workdir>.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
work="${1:?usage: demo.sh <workdir>}"
cd "$here"
cargo build --release -q
export REPOLENS_BIN="$here/target/release/repolens" PYTHONPATH="$here/python"
scripts/make_histories.sh "$work/repos"
for r in human ai hybrid; do
  "$REPOLENS_BIN" analyze "$work/repos/$r" --format table --out "$work/$r.txt"
done
python3 -m repolens_eval synth --out "$work/synth" --repos-per-class 12
python3 -m repolens_eval cv --manifest "$work/synth/manifest.csv" --workdir "$work/cv" > "$work/cv.json"
echo "reports and cv.json in $work"
