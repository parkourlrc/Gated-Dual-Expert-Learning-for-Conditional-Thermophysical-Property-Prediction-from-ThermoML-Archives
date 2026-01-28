$ErrorActionPreference = "Stop"

if (!(Test-Path ".venv")) {
  python -m venv .venv
}

& .\.venv\Scripts\python -m pip install -e .

New-Item -ItemType Directory -Force data\raw | Out-Null
New-Item -ItemType Directory -Force data\processed | Out-Null
New-Item -ItemType Directory -Force runs | Out-Null
New-Item -ItemType Directory -Force paper | Out-Null

$zipPath = "data/raw/tca_221221.zip"
$extractDir = "data/raw/tca_221221"
$bundleUrl = "https://github.com/chalklab/Dataset-NIST-TRC-JSONLD/raw/main/jsonld/tca_221221.zip"

if (!(Test-Path $zipPath)) {
  curl.exe -L -o $zipPath $bundleUrl
}

if (!(Test-Path $extractDir)) {
  Expand-Archive -Force $zipPath $extractDir
}

$inputRoot = Join-Path $extractDir "tca_v1"
$outCsv = "data/processed/tca_mass_density.csv"

& .\.venv\Scripts\python -m physprop.cli build-dataset `
  --input_root $inputRoot `
  --out $outCsv `
  --quantitykind "Mass density"

& .\.venv\Scripts\python -m physprop.cli sweep --config configs/paper_tca_mass_density_sweep.yaml

& .\.venv\Scripts\python scripts/summarize_sweep.py `
  --summary_csv runs/paper_tca_mass_density/sweep_v2/summary.csv `
  --out_md paper/results_tca_mass_density.md

Write-Host "Done. See paper/results_tca_mass_density.md and runs/paper_tca_mass_density/sweep/summary.csv"
