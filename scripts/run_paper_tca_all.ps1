$ErrorActionPreference = "Stop"

if (!(Test-Path ".venv")) {
  python -m venv .venv
}

& .\.venv\Scripts\python -m pip install -e ".[paper]"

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

# Build datasets
& .\.venv\Scripts\python -m physprop.cli build-dataset --input_root $inputRoot --out data/processed/tca_mass_density_pressure_required.csv --quantitykind "Mass density" --require_pressure
& .\.venv\Scripts\python -m physprop.cli build-dataset --input_root $inputRoot --out data/processed/tca_dynamic_viscosity.csv --quantitykind "Dynamic viscosity"

# Dataset stats
& .\.venv\Scripts\python scripts/report_dataset_stats.py --csv data/processed/tca_mass_density_pressure_required.csv --out_json paper/dataset_stats_tca_mass_density.json --out_md paper/dataset_stats_tca_mass_density.md
& .\.venv\Scripts\python scripts/report_dataset_stats.py --csv data/processed/tca_dynamic_viscosity.csv --out_json paper/dataset_stats_tca_dynamic_viscosity.json --out_md paper/dataset_stats_tca_dynamic_viscosity.md

# Baselines
& .\.venv\Scripts\python -m physprop.cli sweep --config configs/paper_tca_mass_density_pressure_required_baseline_sweep.yaml
& .\.venv\Scripts\python scripts/summarize_sweep.py --summary_csv runs/paper_tca_mass_density/baseline_sweep_pressure_required_v1/summary.csv --out_md paper/results_tca_mass_density_pressure_required_baseline_v1.md

# Strong ML baselines (CatBoost)
& .\.venv\Scripts\python -m physprop.cli sweep --config configs/paper_tca_mass_density_pressure_required_baseline_catboost_descfp_depth6_v1.yaml
& .\.venv\Scripts\python scripts/summarize_sweep.py --summary_csv runs/paper_tca_mass_density/baseline_catboost_descfp_depth6_pressure_required_v1/summary.csv --out_md paper/results_tca_mass_density_pressure_required_baseline_catboost_descfp_depth6_v1.md

& .\.venv\Scripts\python -m physprop.cli sweep --config configs/paper_tca_dynamic_viscosity_baseline_sweep.yaml
& .\.venv\Scripts\python scripts/summarize_sweep.py --summary_csv runs/paper_tca_dynamic_viscosity/baseline_sweep_v2/summary.csv --out_md paper/results_tca_dynamic_viscosity_baseline_v2.md

# Methods
& .\.venv\Scripts\python -m physprop.cli sweep --config configs/paper_tca_mass_density_pressure_required_method_catboost_deepres_ridgeood_v1.yaml
& .\.venv\Scripts\python scripts/summarize_sweep.py --summary_csv runs/paper_tca_mass_density/method_catboost_deepres_ridgeood_pressure_required_v1/summary.csv --out_md paper/results_tca_mass_density_pressure_required_method_catboost_deepres_ridgeood_v1.md

& .\.venv\Scripts\python -m physprop.cli sweep --config configs/paper_tca_dynamic_viscosity_method_final_sweep.yaml
& .\.venv\Scripts\python scripts/summarize_sweep.py --summary_csv runs/paper_tca_dynamic_viscosity/method_final_v1/summary.csv --out_md paper/results_tca_dynamic_viscosity_method_final_v1.md

# New best viscosity method (desc+fp, strong regularization, deep residual)
& .\.venv\Scripts\python -m physprop.cli sweep --config configs/paper_tca_dynamic_viscosity_method_xgb_descfp1024_regstrong_v1.yaml
& .\.venv\Scripts\python scripts/summarize_sweep.py --summary_csv runs/paper_tca_dynamic_viscosity/method_xgb_descfp1024_regstrong_v1/summary.csv --out_md paper/results_tca_dynamic_viscosity_method_xgb_descfp1024_regstrong_v1.md

# Deep residual methods (advanced DL module)
& .\.venv\Scripts\python -m physprop.cli sweep --config configs/paper_tca_mass_density_pressure_required_method_dualfeat_xgbdlres_sweep_v1.yaml
& .\.venv\Scripts\python scripts/summarize_sweep.py --summary_csv runs/paper_tca_mass_density/method_dualfeat_pressure_required_xgbdlres_v2/summary.csv --out_md paper/results_tca_mass_density_pressure_required_method_xgbdlres_v2.md

& .\.venv\Scripts\python -m physprop.cli sweep --config configs/paper_tca_dynamic_viscosity_method_xgbdlres_sweep_v1.yaml
& .\.venv\Scripts\python scripts/summarize_sweep.py --summary_csv runs/paper_tca_dynamic_viscosity/method_xgbdlres_v2/summary.csv --out_md paper/results_tca_dynamic_viscosity_method_xgbdlres_v2.md

# Ablations
& .\.venv\Scripts\python -m physprop.cli sweep --config configs/paper_tca_mass_density_pressure_required_ablation_ridge_conditionood_v1.yaml
& .\.venv\Scripts\python scripts/summarize_sweep.py --summary_csv runs/paper_tca_mass_density/ablation_pr_ridge_conditionood_v1/summary.csv --out_md paper/ablation_tca_mass_density_pressure_required_ridge_conditionood_v1.md

& .\.venv\Scripts\python -m physprop.cli sweep --config configs/paper_tca_mass_density_pressure_required_ablation_catboost_deepres_v1.yaml
& .\.venv\Scripts\python scripts/summarize_sweep.py --summary_csv runs/paper_tca_mass_density/ablation_catboost_deepres_pressure_required_v1/summary.csv --out_md paper/ablation_tca_mass_density_pressure_required_catboost_deepres_v1.md

& .\.venv\Scripts\python -m physprop.cli sweep --config configs/paper_tca_dynamic_viscosity_ablation_ridge_extrap.yaml
& .\.venv\Scripts\python scripts/summarize_sweep.py --summary_csv runs/paper_tca_dynamic_viscosity/ablation_ridge_extrap_v1/summary.csv --out_md paper/ablation_tca_dynamic_viscosity_ridge_extrap_v1.md

& .\.venv\Scripts\python -m physprop.cli sweep --config configs/paper_tca_dynamic_viscosity_ablation_xgb_descfp1024_regstrong_v1.yaml
& .\.venv\Scripts\python scripts/summarize_sweep.py --summary_csv runs/paper_tca_dynamic_viscosity/ablation_xgb_descfp1024_regstrong_v1/summary.csv --out_md paper/ablation_tca_dynamic_viscosity_xgb_descfp1024_regstrong_v1.md

# Ablations for deep residual module
& .\.venv\Scripts\python -m physprop.cli sweep --config configs/paper_tca_mass_density_pressure_required_ablation_xgbdlres_v1.yaml
& .\.venv\Scripts\python scripts/summarize_sweep.py --summary_csv runs/paper_tca_mass_density/ablation_pr_xgbdlres_v2/summary.csv --out_md paper/ablation_tca_mass_density_pressure_required_xgbdlres_v2.md

& .\.venv\Scripts\python -m physprop.cli sweep --config configs/paper_tca_dynamic_viscosity_ablation_xgbdlres_v1.yaml
& .\.venv\Scripts\python scripts/summarize_sweep.py --summary_csv runs/paper_tca_dynamic_viscosity/ablation_xgbdlres_v2/summary.csv --out_md paper/ablation_tca_dynamic_viscosity_xgbdlres_v2.md

Write-Host "Done. See paper/paper_project_6parts.md and paper/paper_ready_physprop_TCA.md"
