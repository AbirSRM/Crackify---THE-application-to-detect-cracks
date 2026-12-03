#!/usr/bin/env bash
# Full pipeline: data -> 5 ablation runs -> evaluation -> paper figures
set -e
python scripts/download_deepcrack.py
for V in baseline lfmg edl lfmg_edl full; do
  python train.py --variant "$V" --epochs 100
done
python evaluate.py --runs baseline lfmg edl lfmg_edl full
python make_figures.py
echo "Done. Tables/figures in results/paper. Demo: python app.py"
