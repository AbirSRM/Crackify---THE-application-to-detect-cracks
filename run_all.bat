@echo off
REM Full pipeline on Windows: data -> 5 ablation runs -> evaluation -> paper figures
python scripts\download_deepcrack.py || exit /b 1
for %%V in (baseline lfmg edl lfmg_edl full) do (
    python train.py --variant %%V --epochs 100 || exit /b 1
)
python evaluate.py --runs baseline lfmg edl lfmg_edl full || exit /b 1
python make_figures.py
echo Done. Tables/figures in results\paper. Demo: python app.py
