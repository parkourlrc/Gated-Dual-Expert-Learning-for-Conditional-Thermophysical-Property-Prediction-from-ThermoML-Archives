from __future__ import annotations

import copy
import json
import hashlib
from pathlib import Path
from typing import Any

import pandas as pd

from physprop.config import load_yaml
from physprop.experiment import run_experiment_from_raw


def _as_list(x: Any) -> list[Any]:
    if x is None:
        return []
    if isinstance(x, list):
        return x
    return [x]


def _deep_update(dst: dict[str, Any], src: dict[str, Any]) -> dict[str, Any]:
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _deep_update(dst[k], v)
        else:
            dst[k] = v
    return dst


def run_sweep(*, config_path: Path) -> None:
    base = load_yaml(config_path)
    sweep = base.get("sweep", {})

    out_root = Path(sweep.get("out_dir", "runs/sweep"))
    out_root.mkdir(parents=True, exist_ok=True)

    split_types = _as_list(sweep.get("split_types", ["random", "molecule", "scaffold", "condition_ood"]))
    model_types = _as_list(sweep.get("model_types", ["mean", "ridge", "svr_rbf", "rf", "fp_mlp"]))
    seeds = [int(s) for s in _as_list(sweep.get("seeds", [7]))]
    feature_types = _as_list(sweep.get("feature_types", [base.get("featurize", {}).get("type", "rdkit_desc")]))
    include_conditions_list = _as_list(sweep.get("include_conditions", [base.get("featurize", {}).get("include_conditions", True)]))
    condition_features_list = _as_list(
        sweep.get("condition_features", [base.get("featurize", {}).get("condition_features", "basic")])
    )
    interaction_features_list = _as_list(
        sweep.get("interaction_features", [base.get("featurize", {}).get("interaction_features", "none")])
    )
    weights_types = _as_list(sweep.get("weights_types", [base.get("data", {}).get("weights", {}).get("type", "none")]))
    variants_from_default = "variants" not in sweep
    variants = _as_list(sweep.get("variants", [{"name": "default", "overrides": {}}]))

    rows: list[dict[str, Any]] = []

    for variant in variants:
        if not isinstance(variant, dict):
            raise ValueError("sweep.variants entries must be dicts")
        variant_name = str(variant.get("name", "default"))
        variant_overrides = variant.get("overrides", {})
        if variant_overrides is None:
            variant_overrides = {}
        if not isinstance(variant_overrides, dict):
            raise ValueError("sweep.variants[].overrides must be a dict")

        for seed in seeds:
            for split_type in split_types:
                for feature_type in feature_types:
                    for include_conditions in include_conditions_list:
                        for condition_features in condition_features_list:
                            for interaction_features in interaction_features_list:
                                for weights_type in weights_types:
                                    for model_type in model_types:
                                        raw = copy.deepcopy(base)
                                        raw.setdefault("run", {})["seed"] = seed
                                        raw.setdefault("split", {})["type"] = split_type
                                        raw.setdefault("featurize", {})["type"] = feature_type
                                        raw.setdefault("featurize", {})["include_conditions"] = bool(include_conditions)
                                        raw.setdefault("featurize", {})["condition_features"] = str(condition_features)
                                        raw.setdefault("featurize", {})["interaction_features"] = str(interaction_features)
                                        raw.setdefault("data", {}).setdefault("weights", {})["type"] = str(weights_type)
                                        raw.setdefault("model", {})["type"] = model_type
                                        _deep_update(raw, variant_overrides)

                                        effective_model_type = str(raw.get("model", {}).get("type", model_type))

                                        ood_feature_type = None
                                        ood_include_conditions = None
                                        ood_condition_features = None
                                        ood_interaction_features = None
                                        if effective_model_type in {
                                            "dualfeat_range_gated_xgb_ridge",
                                            "dualfeat_range_gated_xgb_deepres_ridge",
                                        }:
                                            ood_cfg = raw.get("model", {}).get("dualfeat_range_gated_xgb_ridge", {}).get("ood_featurize", {})
                                            if effective_model_type == "dualfeat_range_gated_xgb_deepres_ridge":
                                                ood_cfg = raw.get("model", {}).get("dualfeat_range_gated_xgb_deepres_ridge", {}).get(
                                                "ood_featurize", {}
                                            )
                                            if isinstance(ood_cfg, dict):
                                                ood_feature_type = str(ood_cfg.get("type", feature_type))
                                                ood_include_conditions = bool(ood_cfg.get("include_conditions", include_conditions))
                                                ood_condition_features = str(ood_cfg.get("condition_features", condition_features))
                                                ood_interaction_features = str(ood_cfg.get("interaction_features", interaction_features))

                                        model_tag = effective_model_type
                                        if effective_model_type == "dualfeat_range_gated_xgb_ridge":
                                            model_tag = "dualfeat_rg"
                                        if effective_model_type == "dualfeat_range_gated_xgb_deepres_ridge":
                                            model_tag = "dualfeat_rg_deepres"
                                        if effective_model_type == "range_gated_xgb_deepres_ridge":
                                            model_tag = "rg_deepres"

                                        tag_long = (
                                            f"seed={seed}__split={split_type}__feat={feature_type}"
                                            f"__cond={int(bool(include_conditions))}__condfeat={condition_features}"
                                            f"__inter={interaction_features}__w={weights_type}__model={model_tag}"
                                        )
                                        if not variants_from_default:
                                            tag_long += f"__var={variant_name}"
                                        if effective_model_type in {
                                            "dualfeat_range_gated_xgb_ridge",
                                            "dualfeat_range_gated_xgb_deepres_ridge",
                                        }:
                                            tag_long += f"__ood={ood_feature_type}"

                                        dir_tag = tag_long
                                        metrics_candidate_path = out_root / dir_tag / "metrics.json"
                                        metrics_candidate = str(metrics_candidate_path.resolve())
                                        if len(metrics_candidate) >= 245:
                                            dir_tag = (
                                                f"s={seed}__sp={split_type}__ft={feature_type}"
                                                f"__cf={condition_features}__it={interaction_features}__w={weights_type}"
                                                f"__m={model_tag}"
                                            )
                                            if not variants_from_default:
                                                dir_tag += f"__v={variant_name}"
                                            if effective_model_type in {
                                                "dualfeat_range_gated_xgb_ridge",
                                                "dualfeat_range_gated_xgb_deepres_ridge",
                                            }:
                                                dir_tag += f"__ood={ood_feature_type}"
                                            metrics_candidate = str((out_root / dir_tag / "metrics.json").resolve())
                                            if len(metrics_candidate) >= 245:
                                                h = hashlib.sha1(tag_long.encode("utf-8")).hexdigest()[:12]
                                                dir_tag = f"h={h}"

                                        out_dir = out_root / dir_tag
                                        metrics_path = out_dir / "metrics.json"
                                        if metrics_path.exists():
                                            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
                                            res_metrics = metrics
                                        else:
                                            res = run_experiment_from_raw(raw=raw, config_path=config_path, out_dir=out_dir)
                                            res_metrics = res.metrics
                                        flat = {
                                            "tag": tag_long,
                                            "variant": variant_name,
                                            "seed": seed,
                                            "split": split_type,
                                            "feature_type": feature_type,
                                            "include_conditions": bool(include_conditions),
                                            "condition_features": str(condition_features),
                                            "interaction_features": str(interaction_features),
                                            "ood_feature_type": ood_feature_type,
                                            "ood_include_conditions": ood_include_conditions,
                                            "ood_condition_features": ood_condition_features,
                                            "ood_interaction_features": ood_interaction_features,
                                            "weights_type": str(weights_type),
                                            "model": effective_model_type,
                                            "out_dir": str(out_dir),
                                            "val_mae": res_metrics["val"]["mae"],
                                            "val_rmse": res_metrics["val"]["rmse"],
                                            "val_r2": res_metrics["val"]["r2"],
                                            "test_mae": res_metrics["test"]["mae"],
                                            "test_rmse": res_metrics["test"]["rmse"],
                                            "test_r2": res_metrics["test"]["r2"],
                                            "n_train": res_metrics["split"]["n_train"],
                                            "n_val": res_metrics["split"]["n_val"],
                                            "n_test": res_metrics["split"]["n_test"],
                                        }
                                        rows.append(flat)

    summary = pd.DataFrame(rows).sort_values(["split", "test_rmse", "test_mae"], ascending=[True, True, True])
    summary.to_csv(out_root / "summary.csv", index=False, encoding="utf-8")
    (out_root / "summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
