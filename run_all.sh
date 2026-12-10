#!/usr/bin/env bash
# Execute all notebooks in order; figures/ and results/ are regenerated.
set -euo pipefail
cd "$(dirname "$0")/notebooks"
for nb in 01_explore_data 02_model_design 03_evaluation 04_storytelling; do
  echo "▶ $nb"
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 "$nb.ipynb"
done
