@echo off
REM Optional quick sweep of the two fuzzy hyper-parameters of the full model (~5 min each on RTX 5060 Ti).
REM Pick the run with the best validation ODS/ECE trade-off, then copy it to checkpoints\full.pt
for %%T in (0.5 1.0) do (
  for %%F in (0.25 0.5) do (
    python train.py --variant full --tau %%T --fec-weight %%F --tag _t%%T_f%%F || exit /b 1
  )
)
python evaluate.py --runs full_t0.5_f0.25 full_t0.5_f0.5 full_t1.0_f0.25 full_t1.0_f0.5 --no-corruptions
