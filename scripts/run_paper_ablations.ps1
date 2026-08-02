# Sequential ablations + paper figures (do NOT run two evals in parallel on one GPU).
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = ".\.venv\Scripts\python.exe"

Write-Host "== character-first =="
& $py scripts\05_eval_regression.py --scheme H_finetuned `
  --config configs\ablation\character_first.yaml `
  --out artifacts\eval\runs\ablation_character_first.json

Write-Host "== regional-only (forensic off) =="
& $py scripts\05_eval_regression.py --scheme H_finetuned `
  --config configs\ablation\regional_only.yaml `
  --out artifacts\eval\runs\ablation_regional_only.json

Write-Host "== plot =="
& $py scripts\plot_paper_figures.py
Write-Host "Done. See artifacts\eval\paper_figures\"
