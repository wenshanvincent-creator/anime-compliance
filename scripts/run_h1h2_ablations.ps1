# Sequential H1/H2 ablations (never parallel on one GPU).
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$py = ".\.venv\Scripts\python.exe"
$out = "artifacts\eval\runs"

$existing = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
  Where-Object { $_.CommandLine -match '05_eval_regression' })
if ($existing.Count -gt 0) {
  Write-Error "Refuse to start: $($existing.Count) eval_regression already running. Kill them first."
  exit 1
}

Write-Host "== sync labels =="
& $py scripts\sync_test_labels_h1h2.py

Write-Host "== H1-A feature_first (default config) =="
& $py scripts\05_eval_regression.py --scheme H_finetuned `
  --config config.yaml `
  --out "$out\h1_feature_first.json"

Write-Host "== H1-B character_first =="
& $py scripts\05_eval_regression.py --scheme H_finetuned `
  --config configs\ablation\character_first.yaml `
  --out "$out\h1_character_first.json"

Write-Host "== H2-A regional_only =="
& $py scripts\05_eval_regression.py --scheme H_finetuned `
  --config configs\ablation\regional_only.yaml `
  --out "$out\h2_regional_only.json"

Write-Host "== H2-B regional+forensic (= feature_first default; reuse H1-A if identical) =="
# Default config already has forensic on + feature_first; copy H1-A if present
if (Test-Path "$out\h1_feature_first.json") {
  Copy-Item "$out\h1_feature_first.json" "$out\h2_regional_forensic.json" -Force
  Write-Host "Reused h1_feature_first.json as h2_regional_forensic.json"
} else {
  & $py scripts\05_eval_regression.py --scheme H_finetuned `
    --config config.yaml `
    --out "$out\h2_regional_forensic.json"
}

Write-Host "== summarize =="
& $py scripts\summarize_h1h2.py `
  --feature-first "$out\h1_feature_first.json" `
  --character-first "$out\h1_character_first.json" `
  --regional-only "$out\h2_regional_only.json" `
  --regional-forensic "$out\h2_regional_forensic.json"

Write-Host "Done -> artifacts\eval\paper_figures\table_h1h2.md"
