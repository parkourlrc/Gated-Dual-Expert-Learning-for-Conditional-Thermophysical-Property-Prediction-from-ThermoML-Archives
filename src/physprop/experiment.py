from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from physprop.config import RunConfig, load_yaml, parse_run_config
from physprop.data import DatasetColumns, load_table_dataset
from physprop.featurize import MorganFpConfig, featurize
from physprop.metrics import bin_series, grouped_metrics, regression_metrics
from physprop.models import ModelSpec, build_model
from physprop.split import _murcko_scaffold, make_split


@dataclass(frozen=True)
class ExperimentResult:
    out_dir: Path
    metrics: dict[str, Any]


def _ensure_out_dir(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)


def _fit_estimator_with_optional_sample_weight(
    model: Any, x: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None
) -> None:
    if sample_weight is None:
        model.fit(x, y)
        return

    try:
        model.fit(x, y, sample_weight=sample_weight)
        return
    except TypeError:
        pass
    except ValueError as e:
        # sklearn Pipeline raises ValueError for unsupported top-level sample_weight
        if "Pipeline.fit does not accept the sample_weight parameter" not in str(e):
            raise

    try:
        model.fit(x, y, model__sample_weight=sample_weight)
    except TypeError:
        model.fit(x, y)


def _fit_xgb_regressor(
    model: Any,
    *,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    w_train: np.ndarray | None,
    w_val: np.ndarray | None,
) -> None:
    fit_kwargs: dict[str, Any] = {"eval_set": [(x_val, y_val)], "verbose": False}
    if w_train is not None:
        fit_kwargs["sample_weight"] = w_train
    if w_val is not None:
        fit_kwargs["sample_weight_eval_set"] = [w_val]
    model.fit(x_train, y_train, **fit_kwargs)


def _fit_catboost_regressor(
    model: Any,
    *,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    w_train: np.ndarray | None,
    w_val: np.ndarray | None,
) -> None:
    fit_kwargs: dict[str, Any] = {"eval_set": (x_val, y_val), "use_best_model": True, "verbose": False}
    if w_train is not None:
        fit_kwargs["sample_weight"] = w_train
    model.fit(x_train, y_train, **fit_kwargs)


def _fit_torch_regressor(
    model: Any,
    *,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    w_train: np.ndarray | None,
    w_val: np.ndarray | None,
) -> None:
    model.fit(
        x_train,
        y_train,
        X_val=x_val,
        y_val=y_val,
        sample_weight=w_train,
        sample_weight_val=w_val,
    )


def _fit_numpy_regressor(
    model: Any,
    *,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    w_train: np.ndarray | None,
    w_val: np.ndarray | None,
) -> None:
    model.fit(
        x_train,
        y_train,
        X_val=x_val,
        y_val=y_val,
        sample_weight=w_train,
        sample_weight_val=w_val,
    )


def run_experiment_from_raw(
    *,
    raw: dict[str, Any],
    config_path: Path | None,
    out_dir: Path,
) -> ExperimentResult:
    _ensure_out_dir(out_dir)
    run_cfg: RunConfig = parse_run_config(raw)

    # Data
    data_path = Path(raw["data"]["path"])
    cols_raw = raw["data"].get("columns", {})
    cols = DatasetColumns(
        smiles=cols_raw.get("smiles", "smiles"),
        inchi=cols_raw.get("inchi", "inchi"),
        temperature=cols_raw.get("temperature", "T"),
        pressure=cols_raw.get("pressure", "P"),
        target=cols_raw.get("target", "y"),
        target_error=cols_raw.get("target_error", "y_error"),
        property=cols_raw.get("property", "property"),
    )
    task_property = raw["data"].get("task", {}).get("property", None)
    df = load_table_dataset(data_path, columns=cols, property_name=task_property)
    if len(df) < 10:
        raise ValueError(f"Dataset too small after filtering/cleaning: n={len(df)}")

    y_original = df["y"].to_numpy(dtype=float)

    default_pressure_pa = raw.get("data", {}).get("default_pressure_pa", None)
    if default_pressure_pa is not None:
        default_pressure_pa = float(default_pressure_pa)
        df = df.copy()
        df["P"] = df["P"].fillna(default_pressure_pa)

    # Optional target transform
    transforms = raw.get("data", {}).get("transforms", {})
    log_target = bool(transforms.get("log_target", False))
    eval_on_original = bool(transforms.get("eval_on_original_scale", False))
    if log_target:
        if np.any(df["y"].to_numpy() <= 0):
            raise ValueError("log_target=true requires all y > 0")
        df = df.copy()
        df["y"] = np.log(df["y"].to_numpy(dtype=float))

    # Optional de-duplication / aggregation
    dedup = raw.get("data", {}).get("dedup", {})
    dedup_enabled = bool(dedup.get("enabled", False))
    if dedup_enabled:
        df = (
            df.groupby(["smiles_canon", "T", "P"], as_index=False, dropna=False)
            .agg(y=("y", "mean"))
            .reset_index(drop=True)
        )
        y_original = df["y"].to_numpy(dtype=float) if not log_target else np.exp(df["y"].to_numpy(dtype=float))

    # Split
    split_cfg = raw.get("split", {})
    split_type = split_cfg.get("type", "scaffold")
    train_size = float(split_cfg.get("train_size", 0.8))
    val_size = float(split_cfg.get("val_size", 0.1))
    test_size = float(split_cfg.get("test_size", 0.1))
    cond_q = float(split_cfg.get("condition_ood", {}).get("quantile", 0.8))
    split = make_split(
        df,
        split_type=split_type,
        seed=run_cfg.seed,
        train_size=train_size,
        val_size=val_size,
        test_size=test_size,
        condition_ood_quantile=cond_q,
    )

    # Featurize
    feat_cfg = raw.get("featurize", {})
    feature_type = feat_cfg.get("type", "rdkit_desc")
    include_conditions = bool(feat_cfg.get("include_conditions", True))
    condition_features = str(feat_cfg.get("condition_features", "basic"))
    interaction_features = str(feat_cfg.get("interaction_features", "none"))
    mcfg_raw = feat_cfg.get("morgan_fp", {})
    mcfg = MorganFpConfig(radius=int(mcfg_raw.get("radius", 2)), n_bits=int(mcfg_raw.get("n_bits", 2048)))

    x_all, feat_meta = featurize(
        df,
        feature_type=feature_type,
        morgan=mcfg,
        include_conditions=include_conditions,
        condition_features=condition_features,
        interaction_features=interaction_features,
    )
    y_all = df["y"].to_numpy(dtype=float)
    y_all_original = y_original

    # Optional sample weighting using reported uncertainties
    weights_cfg = raw.get("data", {}).get("weights", {})
    weights_type = str(weights_cfg.get("type", "none")).strip().lower()
    weights_eps = float(weights_cfg.get("epsilon", 1e-12))
    weights_clip_max = weights_cfg.get("clip_max", None)
    weights = None
    if weights_type != "none":
        if "y_error" not in df.columns:
            raise ValueError("weights enabled but dataset has no target_error/y_error column")
        y_err = df["y_error"].to_numpy(dtype=float)
        if np.any(~np.isfinite(y_err)):
            y_err = np.nan_to_num(y_err, nan=np.nanmedian(y_err[np.isfinite(y_err)]))
        if weights_type == "inv_var":
            w = 1.0 / (np.maximum(y_err, 0.0) ** 2 + weights_eps)
        elif weights_type == "inv_var_log":
            # Approximate std in log-space: sigma_log ~= sigma_y / y
            y0 = np.maximum(y_all_original, weights_eps)
            sigma_log = np.maximum(y_err / y0, 0.0)
            w = 1.0 / (sigma_log**2 + weights_eps)
        else:
            raise ValueError(f"Unknown weights.type: {weights_type}")
        if weights_clip_max is not None:
            w = np.minimum(w, float(weights_clip_max))
        weights = w.astype(float)

    x_train, y_train = x_all[split.train], y_all[split.train]
    x_val, y_val = x_all[split.val], y_all[split.val]
    x_test, y_test = x_all[split.test], y_all[split.test]
    w_train = None if weights is None else weights[split.train]
    w_val = None if weights is None else weights[split.val]

    # Model
    model_cfg = raw.get("model", {})
    model_type = str(model_cfg.get("type", "ridge")).strip()

    model_artifact: Any
    model_meta: dict[str, Any]

    if model_type == "ridge_xgb_residual":
        ridge_params = dict(model_cfg.get("ridge", {}))
        ridge_params["seed"] = run_cfg.seed
        xgb_params = dict(model_cfg.get("xgb", {}))
        xgb_params["seed"] = run_cfg.seed

        hybrid_cfg = dict(model_cfg.get("ridge_xgb_residual", {}))
        residual_features = str(hybrid_cfg.get("residual_features", "struct_only")).strip().lower()
        if residual_features not in {"struct_only", "all"}:
            raise ValueError("ridge_xgb_residual.residual_features must be 'struct_only' or 'all'")

        n_struct = int(feat_meta.get("n_struct", x_all.shape[1]))
        if residual_features == "struct_only":
            x_train_res = x_train[:, :n_struct]
            x_val_res = x_val[:, :n_struct]
            x_test_res = x_test[:, :n_struct]
        else:
            x_train_res, x_val_res, x_test_res = x_train, x_val, x_test

        base = build_model(ModelSpec(model_type="ridge", params=ridge_params))
        residual = build_model(ModelSpec(model_type="xgb", params=xgb_params))

        _fit_estimator_with_optional_sample_weight(base, x_train, y_train, w_train)
        yhat_train_base = np.asarray(base.predict(x_train), dtype=float)
        yhat_val_base = np.asarray(base.predict(x_val), dtype=float)
        yhat_test_base = np.asarray(base.predict(x_test), dtype=float)

        r_train = y_train - yhat_train_base
        r_val = y_val - yhat_val_base
        _fit_xgb_regressor(
            residual,
            x_train=x_train_res,
            y_train=r_train,
            x_val=x_val_res,
            y_val=r_val,
            w_train=w_train,
            w_val=w_val,
        )

        yhat_val = yhat_val_base + np.asarray(residual.predict(x_val_res), dtype=float)
        yhat_test = yhat_test_base + np.asarray(residual.predict(x_test_res), dtype=float)

        model_artifact = {
            "type": model_type,
            "base": base,
            "residual": residual,
            "residual_features": residual_features,
            "n_struct": n_struct,
        }
        model_meta = {
            "type": model_type,
            "base": {"type": "ridge", "params": ridge_params},
            "residual": {"type": "xgb", "params": xgb_params},
            "residual_features": residual_features,
        }
    elif model_type == "range_gated_xgb_ridge":
        ridge_params = dict(model_cfg.get("ridge", {}))
        ridge_params["seed"] = run_cfg.seed
        xgb_params = dict(model_cfg.get("xgb", {}))
        xgb_params["seed"] = run_cfg.seed

        gate_cfg = dict(model_cfg.get("range_gated_xgb_ridge", {}))
        in_range_use_weights = bool(gate_cfg.get("in_range_use_weights", False))
        ood_use_weights = bool(gate_cfg.get("ood_use_weights", True))
        in_range_cond_dim = gate_cfg.get("in_range_cond_dim", None)

        n_struct = int(feat_meta.get("n_struct", x_all.shape[1]))
        n_cond = int(feat_meta.get("n_cond", 0))
        if in_range_cond_dim is None:
            base_end = n_struct + n_cond
        else:
            in_range_cond_dim = int(in_range_cond_dim)
            if in_range_cond_dim < 0:
                raise ValueError("range_gated_xgb_ridge.in_range_cond_dim must be >= 0")
            if in_range_cond_dim > n_cond:
                raise ValueError("range_gated_xgb_ridge.in_range_cond_dim cannot exceed featurize.n_cond")
            base_end = n_struct + in_range_cond_dim
        if base_end <= 0 or base_end > x_train.shape[1]:
            raise ValueError("range_gated_xgb_ridge requires structure (+ optional condition) features")

        x_train_base = x_train[:, :base_end]
        x_val_base = x_val[:, :base_end]
        x_test_base = x_test[:, :base_end]

        model_in = build_model(ModelSpec(model_type="xgb", params=xgb_params))
        model_ood = build_model(ModelSpec(model_type="ridge", params=ridge_params))

        _fit_xgb_regressor(
            model_in,
            x_train=x_train_base,
            y_train=y_train,
            x_val=x_val_base,
            y_val=y_val,
            w_train=w_train if in_range_use_weights else None,
            w_val=w_val if in_range_use_weights else None,
        )
        _fit_estimator_with_optional_sample_weight(model_ood, x_train, y_train, w_train if ood_use_weights else None)

        pred_in_val = np.asarray(model_in.predict(x_val_base), dtype=float)
        pred_in_test = np.asarray(model_in.predict(x_test_base), dtype=float)
        pred_ood_val = np.asarray(model_ood.predict(x_val), dtype=float)
        pred_ood_test = np.asarray(model_ood.predict(x_test), dtype=float)

        fit_idx = np.concatenate([split.train, split.val])
        t_fit = df.iloc[fit_idx]["T"].to_numpy(dtype=float)
        t_min = float(np.min(t_fit))
        t_max = float(np.max(t_fit))
        t_val = df.iloc[split.val]["T"].to_numpy(dtype=float)
        t_test = df.iloc[split.test]["T"].to_numpy(dtype=float)
        val_ood_mask = (t_val < t_min) | (t_val > t_max)
        test_ood_mask = (t_test < t_min) | (t_test > t_max)

        yhat_val = np.where(val_ood_mask, pred_ood_val, pred_in_val)
        yhat_test = np.where(test_ood_mask, pred_ood_test, pred_in_test)

        model_artifact = {
            "type": model_type,
            "in_range": model_in,
            "ood": model_ood,
            "gate": "temperature_trainval_range",
            "t_train_min": t_min,
            "t_train_max": t_max,
            "base_end": base_end,
            "in_range_cond_dim": in_range_cond_dim,
            "in_range_use_weights": in_range_use_weights,
            "ood_use_weights": ood_use_weights,
        }
        model_meta = {
            "type": model_type,
            "in_range": {"type": "xgb", "params": xgb_params, "use_weights": in_range_use_weights},
            "ood": {"type": "ridge", "params": ridge_params, "use_weights": ood_use_weights},
            "gate": {"type": "temperature_trainval_range", "t_train_min": t_min, "t_train_max": t_max},
            "in_range_cond_dim": in_range_cond_dim,
        }
    elif model_type == "range_gated_xgb_deepres_ridge":
        ridge_params = dict(model_cfg.get("ridge", {}))
        ridge_params["seed"] = run_cfg.seed
        xgb_params = dict(model_cfg.get("xgb", {}))
        xgb_params["seed"] = run_cfg.seed

        gate_cfg = dict(model_cfg.get("range_gated_xgb_deepres_ridge", {}))
        in_range_use_weights = bool(gate_cfg.get("in_range_use_weights", False))
        ood_use_weights = bool(gate_cfg.get("ood_use_weights", True))
        in_range_cond_dim = gate_cfg.get("in_range_cond_dim", None)
        residual_alpha_max = float(gate_cfg.get("residual_alpha_max", 1.0))
        if residual_alpha_max <= 0:
            raise ValueError("range_gated_xgb_deepres_ridge.residual_alpha_max must be > 0")

        n_struct = int(feat_meta.get("n_struct", x_all.shape[1]))
        n_cond = int(feat_meta.get("n_cond", 0))
        if in_range_cond_dim is None:
            base_end = n_struct + n_cond
            in_range_cond_dim = n_cond
        else:
            in_range_cond_dim = int(in_range_cond_dim)
            if in_range_cond_dim < 0:
                raise ValueError("range_gated_xgb_deepres_ridge.in_range_cond_dim must be >= 0")
            if in_range_cond_dim > n_cond:
                raise ValueError("range_gated_xgb_deepres_ridge.in_range_cond_dim cannot exceed featurize.n_cond")
            base_end = n_struct + in_range_cond_dim
        if base_end <= 0 or base_end > x_train.shape[1]:
            raise ValueError("range_gated_xgb_deepres_ridge requires structure (+ optional condition) features")

        x_train_base = x_train[:, :base_end]
        x_val_base = x_val[:, :base_end]
        x_test_base = x_test[:, :base_end]

        model_in = build_model(ModelSpec(model_type="xgb", params=xgb_params))
        model_ood = build_model(ModelSpec(model_type="ridge", params=ridge_params))

        _fit_xgb_regressor(
            model_in,
            x_train=x_train_base,
            y_train=y_train,
            x_val=x_val_base,
            y_val=y_val,
            w_train=w_train if in_range_use_weights else None,
            w_val=w_val if in_range_use_weights else None,
        )
        _fit_estimator_with_optional_sample_weight(model_ood, x_train, y_train, w_train if ood_use_weights else None)

        pred_in_train = np.asarray(model_in.predict(x_train_base), dtype=float)
        pred_in_val = np.asarray(model_in.predict(x_val_base), dtype=float)
        pred_in_test = np.asarray(model_in.predict(x_test_base), dtype=float)

        deep_params = dict(model_cfg.get("np_film_mlp", {}))
        deep_params["seed"] = run_cfg.seed
        deep_params.setdefault("n_struct", n_struct)
        deep_params.setdefault("n_cond", in_range_cond_dim)
        model_residual = build_model(ModelSpec(model_type="np_film_mlp", params=deep_params))

        y_train_res = y_train - pred_in_train
        y_val_res = y_val - pred_in_val
        _fit_numpy_regressor(
            model_residual,
            x_train=x_train_base,
            y_train=y_train_res,
            x_val=x_val_base,
            y_val=y_val_res,
            w_train=w_train if in_range_use_weights else None,
            w_val=w_val if in_range_use_weights else None,
        )

        pred_res_val = np.asarray(model_residual.predict(x_val_base), dtype=float)
        pred_res_test = np.asarray(model_residual.predict(x_test_base), dtype=float)

        # Validation-optimized residual scaling to prevent degradation (alpha=0 falls back to XGB).
        num = float(np.dot(pred_res_val, (y_val - pred_in_val)))
        den = float(np.dot(pred_res_val, pred_res_val)) + 1e-12
        residual_alpha = float(np.clip(num / den, 0.0, residual_alpha_max))
        pred_in_val = pred_in_val + residual_alpha * pred_res_val
        pred_in_test = pred_in_test + residual_alpha * pred_res_test

        pred_ood_val = np.asarray(model_ood.predict(x_val), dtype=float)
        pred_ood_test = np.asarray(model_ood.predict(x_test), dtype=float)

        fit_idx = np.concatenate([split.train, split.val])
        t_fit = df.iloc[fit_idx]["T"].to_numpy(dtype=float)
        t_min = float(np.min(t_fit))
        t_max = float(np.max(t_fit))
        t_val = df.iloc[split.val]["T"].to_numpy(dtype=float)
        t_test = df.iloc[split.test]["T"].to_numpy(dtype=float)
        val_ood_mask = (t_val < t_min) | (t_val > t_max)
        test_ood_mask = (t_test < t_min) | (t_test > t_max)

        yhat_val = np.where(val_ood_mask, pred_ood_val, pred_in_val)
        yhat_test = np.where(test_ood_mask, pred_ood_test, pred_in_test)

        model_artifact = {
            "type": model_type,
            "in_range": model_in,
            "residual": model_residual,
            "ood": model_ood,
            "gate": "temperature_trainval_range",
            "t_train_min": t_min,
            "t_train_max": t_max,
            "base_end": base_end,
            "in_range_cond_dim": in_range_cond_dim,
            "residual_alpha": residual_alpha,
            "residual_alpha_max": residual_alpha_max,
            "in_range_use_weights": in_range_use_weights,
            "ood_use_weights": ood_use_weights,
        }
        model_meta = {
            "type": model_type,
            "in_range": {"type": "xgb", "params": xgb_params, "use_weights": in_range_use_weights},
            "residual": {
                "type": "np_film_mlp",
                "params": deep_params,
                "use_weights": in_range_use_weights,
                "alpha": residual_alpha,
                "alpha_max": residual_alpha_max,
            },
            "ood": {"type": "ridge", "params": ridge_params, "use_weights": ood_use_weights},
            "gate": {"type": "temperature_trainval_range", "t_train_min": t_min, "t_train_max": t_max},
            "in_range_cond_dim": in_range_cond_dim,
        }
    elif model_type == "dualfeat_range_gated_xgb_ridge":
        ridge_params = dict(model_cfg.get("ridge", {}))
        ridge_params["seed"] = run_cfg.seed
        xgb_params = dict(model_cfg.get("xgb", {}))
        xgb_params["seed"] = run_cfg.seed

        gate_cfg = dict(model_cfg.get("dualfeat_range_gated_xgb_ridge", {}))
        in_range_use_weights = bool(gate_cfg.get("in_range_use_weights", False))
        ood_use_weights = bool(gate_cfg.get("ood_use_weights", True))
        in_range_cond_dim = gate_cfg.get("in_range_cond_dim", None)

        ood_feat_cfg = dict(gate_cfg.get("ood_featurize", {}))
        ood_feature_type = str(ood_feat_cfg.get("type", feature_type)).strip()
        ood_include_conditions = bool(ood_feat_cfg.get("include_conditions", include_conditions))
        ood_condition_features = str(ood_feat_cfg.get("condition_features", condition_features)).strip()
        ood_interaction_features = str(ood_feat_cfg.get("interaction_features", interaction_features)).strip()
        ood_mcfg_raw = ood_feat_cfg.get("morgan_fp", mcfg_raw)
        ood_mcfg = MorganFpConfig(
            radius=int(ood_mcfg_raw.get("radius", mcfg.radius)), n_bits=int(ood_mcfg_raw.get("n_bits", mcfg.n_bits))
        )

        x_ood_all, feat_meta_ood = featurize(
            df,
            feature_type=ood_feature_type,
            morgan=ood_mcfg,
            include_conditions=ood_include_conditions,
            condition_features=ood_condition_features,
            interaction_features=ood_interaction_features,
        )

        x_train_in, y_train_in = x_train, y_train
        x_val_in, y_val_in = x_val, y_val
        x_test_in, y_test_in = x_test, y_test

        x_train_ood, y_train_ood = x_ood_all[split.train], y_train
        x_val_ood, y_val_ood = x_ood_all[split.val], y_val
        x_test_ood, y_test_ood = x_ood_all[split.test], y_test

        n_struct_in = int(feat_meta.get("n_struct", x_train_in.shape[1]))
        n_cond_in = int(feat_meta.get("n_cond", 0))
        if in_range_cond_dim is None:
            base_end = n_struct_in + n_cond_in
        else:
            in_range_cond_dim = int(in_range_cond_dim)
            if in_range_cond_dim < 0:
                raise ValueError("dualfeat_range_gated_xgb_ridge.in_range_cond_dim must be >= 0")
            if in_range_cond_dim > n_cond_in:
                raise ValueError("dualfeat_range_gated_xgb_ridge.in_range_cond_dim cannot exceed featurize.n_cond")
            base_end = n_struct_in + in_range_cond_dim
        if base_end <= 0 or base_end > x_train_in.shape[1]:
            raise ValueError("dualfeat_range_gated_xgb_ridge requires structure (+ optional condition) features")

        x_train_in_base = x_train_in[:, :base_end]
        x_val_in_base = x_val_in[:, :base_end]
        x_test_in_base = x_test_in[:, :base_end]

        model_in = build_model(ModelSpec(model_type="xgb", params=xgb_params))
        model_ood = build_model(ModelSpec(model_type="ridge", params=ridge_params))

        _fit_xgb_regressor(
            model_in,
            x_train=x_train_in_base,
            y_train=y_train_in,
            x_val=x_val_in_base,
            y_val=y_val_in,
            w_train=w_train if in_range_use_weights else None,
            w_val=w_val if in_range_use_weights else None,
        )
        _fit_estimator_with_optional_sample_weight(model_ood, x_train_ood, y_train_ood, w_train if ood_use_weights else None)

        pred_in_val = np.asarray(model_in.predict(x_val_in_base), dtype=float)
        pred_in_test = np.asarray(model_in.predict(x_test_in_base), dtype=float)
        pred_ood_val = np.asarray(model_ood.predict(x_val_ood), dtype=float)
        pred_ood_test = np.asarray(model_ood.predict(x_test_ood), dtype=float)

        fit_idx = np.concatenate([split.train, split.val])
        t_fit = df.iloc[fit_idx]["T"].to_numpy(dtype=float)
        t_min = float(np.min(t_fit))
        t_max = float(np.max(t_fit))
        t_val = df.iloc[split.val]["T"].to_numpy(dtype=float)
        t_test = df.iloc[split.test]["T"].to_numpy(dtype=float)
        val_ood_mask = (t_val < t_min) | (t_val > t_max)
        test_ood_mask = (t_test < t_min) | (t_test > t_max)

        yhat_val = np.where(val_ood_mask, pred_ood_val, pred_in_val)
        yhat_test = np.where(test_ood_mask, pred_ood_test, pred_in_test)

        model_artifact = {
            "type": model_type,
            "in_range": model_in,
            "ood": model_ood,
            "gate": "temperature_trainval_range",
            "t_train_min": t_min,
            "t_train_max": t_max,
            "base_end": base_end,
            "in_range_cond_dim": in_range_cond_dim,
            "in_range_use_weights": in_range_use_weights,
            "ood_use_weights": ood_use_weights,
            "ood_featurize": feat_meta_ood,
        }
        model_meta = {
            "type": model_type,
            "in_range": {"type": "xgb", "params": xgb_params, "use_weights": in_range_use_weights, "featurize": feat_meta},
            "ood": {"type": "ridge", "params": ridge_params, "use_weights": ood_use_weights, "featurize": feat_meta_ood},
            "gate": {"type": "temperature_trainval_range", "t_train_min": t_min, "t_train_max": t_max},
            "in_range_cond_dim": in_range_cond_dim,
        }
    elif model_type == "range_gated_deep_ridge":
        ridge_params = dict(model_cfg.get("ridge", {}))
        ridge_params["seed"] = run_cfg.seed

        gate_cfg = dict(model_cfg.get("range_gated_deep_ridge", {}))
        deep_use_weights = bool(gate_cfg.get("in_range_use_weights", False))
        ood_use_weights = bool(gate_cfg.get("ood_use_weights", True))
        in_range_cond_dim = gate_cfg.get("in_range_cond_dim", None)

        n_struct = int(feat_meta.get("n_struct", x_all.shape[1]))
        n_cond = int(feat_meta.get("n_cond", 0))
        if in_range_cond_dim is None:
            base_end = n_struct + n_cond
            in_range_cond_dim = n_cond
        else:
            in_range_cond_dim = int(in_range_cond_dim)
            if in_range_cond_dim < 0:
                raise ValueError("range_gated_deep_ridge.in_range_cond_dim must be >= 0")
            if in_range_cond_dim > n_cond:
                raise ValueError("range_gated_deep_ridge.in_range_cond_dim cannot exceed featurize.n_cond")
            base_end = n_struct + in_range_cond_dim
        if base_end <= 0 or base_end > x_train.shape[1]:
            raise ValueError("range_gated_deep_ridge requires structure (+ optional condition) features")

        x_train_base = x_train[:, :base_end]
        x_val_base = x_val[:, :base_end]
        x_test_base = x_test[:, :base_end]

        deep_params = dict(model_cfg.get("np_film_mlp", {}))
        deep_params["seed"] = run_cfg.seed
        deep_params.setdefault("n_struct", n_struct)
        deep_params.setdefault("n_cond", in_range_cond_dim)
        model_in = build_model(ModelSpec(model_type="np_film_mlp", params=deep_params))
        model_ood = build_model(ModelSpec(model_type="ridge", params=ridge_params))

        _fit_numpy_regressor(
            model_in,
            x_train=x_train_base,
            y_train=y_train,
            x_val=x_val_base,
            y_val=y_val,
            w_train=w_train if deep_use_weights else None,
            w_val=w_val if deep_use_weights else None,
        )
        _fit_estimator_with_optional_sample_weight(model_ood, x_train, y_train, w_train if ood_use_weights else None)

        pred_in_val = np.asarray(model_in.predict(x_val_base), dtype=float)
        pred_in_test = np.asarray(model_in.predict(x_test_base), dtype=float)
        pred_ood_val = np.asarray(model_ood.predict(x_val), dtype=float)
        pred_ood_test = np.asarray(model_ood.predict(x_test), dtype=float)

        fit_idx = np.concatenate([split.train, split.val])
        t_fit = df.iloc[fit_idx]["T"].to_numpy(dtype=float)
        t_min = float(np.min(t_fit))
        t_max = float(np.max(t_fit))
        t_val = df.iloc[split.val]["T"].to_numpy(dtype=float)
        t_test = df.iloc[split.test]["T"].to_numpy(dtype=float)
        val_ood_mask = (t_val < t_min) | (t_val > t_max)
        test_ood_mask = (t_test < t_min) | (t_test > t_max)

        yhat_val = np.where(val_ood_mask, pred_ood_val, pred_in_val)
        yhat_test = np.where(test_ood_mask, pred_ood_test, pred_in_test)

        model_artifact = {
            "type": model_type,
            "in_range": model_in,
            "ood": model_ood,
            "gate": "temperature_trainval_range",
            "t_train_min": t_min,
            "t_train_max": t_max,
            "base_end": base_end,
            "in_range_cond_dim": in_range_cond_dim,
            "in_range_use_weights": deep_use_weights,
            "ood_use_weights": ood_use_weights,
        }
        model_meta = {
            "type": model_type,
            "in_range": {"type": "np_film_mlp", "params": deep_params, "use_weights": deep_use_weights},
            "ood": {"type": "ridge", "params": ridge_params, "use_weights": ood_use_weights},
            "gate": {"type": "temperature_trainval_range", "t_train_min": t_min, "t_train_max": t_max},
            "in_range_cond_dim": in_range_cond_dim,
        }
    elif model_type == "dualfeat_range_gated_deep_ridge":
        ridge_params = dict(model_cfg.get("ridge", {}))
        ridge_params["seed"] = run_cfg.seed

        gate_cfg = dict(model_cfg.get("dualfeat_range_gated_deep_ridge", {}))
        deep_use_weights = bool(gate_cfg.get("in_range_use_weights", False))
        ood_use_weights = bool(gate_cfg.get("ood_use_weights", True))
        in_range_cond_dim = gate_cfg.get("in_range_cond_dim", None)

        ood_feat_cfg = dict(gate_cfg.get("ood_featurize", {}))
        ood_feature_type = str(ood_feat_cfg.get("type", feature_type)).strip()
        ood_include_conditions = bool(ood_feat_cfg.get("include_conditions", include_conditions))
        ood_condition_features = str(ood_feat_cfg.get("condition_features", condition_features)).strip()
        ood_interaction_features = str(ood_feat_cfg.get("interaction_features", interaction_features)).strip()
        ood_mcfg_raw = ood_feat_cfg.get("morgan_fp", mcfg_raw)
        ood_mcfg = MorganFpConfig(
            radius=int(ood_mcfg_raw.get("radius", mcfg.radius)), n_bits=int(ood_mcfg_raw.get("n_bits", mcfg.n_bits))
        )

        x_ood_all, feat_meta_ood = featurize(
            df,
            feature_type=ood_feature_type,
            morgan=ood_mcfg,
            include_conditions=ood_include_conditions,
            condition_features=ood_condition_features,
            interaction_features=ood_interaction_features,
        )

        x_train_in, y_train_in = x_train, y_train
        x_val_in, y_val_in = x_val, y_val
        x_test_in, y_test_in = x_test, y_test

        x_train_ood, y_train_ood = x_ood_all[split.train], y_train
        x_val_ood, y_val_ood = x_ood_all[split.val], y_val
        x_test_ood, y_test_ood = x_ood_all[split.test], y_test

        n_struct_in = int(feat_meta.get("n_struct", x_train_in.shape[1]))
        n_cond_in = int(feat_meta.get("n_cond", 0))
        if in_range_cond_dim is None:
            base_end = n_struct_in + n_cond_in
            in_range_cond_dim = n_cond_in
        else:
            in_range_cond_dim = int(in_range_cond_dim)
            if in_range_cond_dim < 0:
                raise ValueError("dualfeat_range_gated_deep_ridge.in_range_cond_dim must be >= 0")
            if in_range_cond_dim > n_cond_in:
                raise ValueError("dualfeat_range_gated_deep_ridge.in_range_cond_dim cannot exceed featurize.n_cond")
            base_end = n_struct_in + in_range_cond_dim
        if base_end <= 0 or base_end > x_train_in.shape[1]:
            raise ValueError("dualfeat_range_gated_deep_ridge requires structure (+ optional condition) features")

        x_train_in_base = x_train_in[:, :base_end]
        x_val_in_base = x_val_in[:, :base_end]
        x_test_in_base = x_test_in[:, :base_end]

        deep_params = dict(model_cfg.get("np_film_mlp", {}))
        deep_params["seed"] = run_cfg.seed
        deep_params.setdefault("n_struct", n_struct_in)
        deep_params.setdefault("n_cond", in_range_cond_dim)
        model_in = build_model(ModelSpec(model_type="np_film_mlp", params=deep_params))
        model_ood = build_model(ModelSpec(model_type="ridge", params=ridge_params))

        _fit_numpy_regressor(
            model_in,
            x_train=x_train_in_base,
            y_train=y_train_in,
            x_val=x_val_in_base,
            y_val=y_val_in,
            w_train=w_train if deep_use_weights else None,
            w_val=w_val if deep_use_weights else None,
        )
        _fit_estimator_with_optional_sample_weight(model_ood, x_train_ood, y_train_ood, w_train if ood_use_weights else None)

        pred_in_val = np.asarray(model_in.predict(x_val_in_base), dtype=float)
        pred_in_test = np.asarray(model_in.predict(x_test_in_base), dtype=float)
        pred_ood_val = np.asarray(model_ood.predict(x_val_ood), dtype=float)
        pred_ood_test = np.asarray(model_ood.predict(x_test_ood), dtype=float)

        fit_idx = np.concatenate([split.train, split.val])
        t_fit = df.iloc[fit_idx]["T"].to_numpy(dtype=float)
        t_min = float(np.min(t_fit))
        t_max = float(np.max(t_fit))
        t_val = df.iloc[split.val]["T"].to_numpy(dtype=float)
        t_test = df.iloc[split.test]["T"].to_numpy(dtype=float)
        val_ood_mask = (t_val < t_min) | (t_val > t_max)
        test_ood_mask = (t_test < t_min) | (t_test > t_max)

        yhat_val = np.where(val_ood_mask, pred_ood_val, pred_in_val)
        yhat_test = np.where(test_ood_mask, pred_ood_test, pred_in_test)

        model_artifact = {
            "type": model_type,
            "in_range": model_in,
            "ood": model_ood,
            "gate": "temperature_trainval_range",
            "t_train_min": t_min,
            "t_train_max": t_max,
            "base_end": base_end,
            "in_range_cond_dim": in_range_cond_dim,
            "in_range_use_weights": deep_use_weights,
            "ood_use_weights": ood_use_weights,
            "ood_featurize": feat_meta_ood,
        }
        model_meta = {
            "type": model_type,
            "in_range": {"type": "np_film_mlp", "params": deep_params, "use_weights": deep_use_weights, "featurize": feat_meta},
            "ood": {"type": "ridge", "params": ridge_params, "use_weights": ood_use_weights, "featurize": feat_meta_ood},
            "gate": {"type": "temperature_trainval_range", "t_train_min": t_min, "t_train_max": t_max},
            "in_range_cond_dim": in_range_cond_dim,
        }
    elif model_type == "dualfeat_range_gated_catboost_xgb_ridge":
        ridge_params = dict(model_cfg.get("ridge", {}))
        ridge_params["seed"] = run_cfg.seed
        xgb_params = dict(model_cfg.get("xgb", {}))
        xgb_params["seed"] = run_cfg.seed
        cat_params = dict(model_cfg.get("catboost", {}))
        cat_params["seed"] = run_cfg.seed

        gate_cfg = dict(model_cfg.get("dualfeat_range_gated_catboost_xgb_ridge", {}))
        in_range_use_weights = bool(gate_cfg.get("in_range_use_weights", False))
        ood_use_weights = bool(gate_cfg.get("ood_use_weights", True))
        in_range_cond_dim = gate_cfg.get("in_range_cond_dim", None)

        ood_feat_cfg = dict(gate_cfg.get("ood_featurize", {}))
        ood_feature_type = str(ood_feat_cfg.get("type", feature_type)).strip()
        ood_include_conditions = bool(ood_feat_cfg.get("include_conditions", include_conditions))
        ood_condition_features = str(ood_feat_cfg.get("condition_features", condition_features)).strip()
        ood_interaction_features = str(ood_feat_cfg.get("interaction_features", interaction_features)).strip()
        ood_mcfg_raw = ood_feat_cfg.get("morgan_fp", mcfg_raw)
        ood_mcfg = MorganFpConfig(
            radius=int(ood_mcfg_raw.get("radius", mcfg.radius)), n_bits=int(ood_mcfg_raw.get("n_bits", mcfg.n_bits))
        )

        x_ood_all, feat_meta_ood = featurize(
            df,
            feature_type=ood_feature_type,
            morgan=ood_mcfg,
            include_conditions=ood_include_conditions,
            condition_features=ood_condition_features,
            interaction_features=ood_interaction_features,
        )

        n_struct_in = int(feat_meta.get("n_struct", x_train.shape[1]))
        n_cond_in = int(feat_meta.get("n_cond", 0))
        if in_range_cond_dim is None:
            base_end = n_struct_in + n_cond_in
            in_range_cond_dim = n_cond_in
        else:
            in_range_cond_dim = int(in_range_cond_dim)
            if in_range_cond_dim < 0:
                raise ValueError("dualfeat_range_gated_catboost_xgb_ridge.in_range_cond_dim must be >= 0")
            if in_range_cond_dim > n_cond_in:
                raise ValueError("dualfeat_range_gated_catboost_xgb_ridge.in_range_cond_dim cannot exceed featurize.n_cond")
            base_end = n_struct_in + in_range_cond_dim
        if base_end <= 0 or base_end > x_train.shape[1]:
            raise ValueError("dualfeat_range_gated_catboost_xgb_ridge requires structure (+ optional condition) features")

        x_train_in_base = x_train[:, :base_end]
        x_val_in_base = x_val[:, :base_end]
        x_test_in_base = x_test[:, :base_end]
        x_train_ood = x_ood_all[split.train]
        x_val_ood = x_ood_all[split.val]
        x_test_ood = x_ood_all[split.test]

        model_xgb = build_model(ModelSpec(model_type="xgb", params=xgb_params))
        model_cat = build_model(ModelSpec(model_type="catboost", params=cat_params))
        model_ood = build_model(ModelSpec(model_type="ridge", params=ridge_params))

        _fit_xgb_regressor(
            model_xgb,
            x_train=x_train_in_base,
            y_train=y_train,
            x_val=x_val_in_base,
            y_val=y_val,
            w_train=w_train if in_range_use_weights else None,
            w_val=w_val if in_range_use_weights else None,
        )
        _fit_catboost_regressor(
            model_cat,
            x_train=x_train_in_base,
            y_train=y_train,
            x_val=x_val_in_base,
            y_val=y_val,
            w_train=w_train if in_range_use_weights else None,
            w_val=w_val if in_range_use_weights else None,
        )
        _fit_estimator_with_optional_sample_weight(model_ood, x_train_ood, y_train, w_train if ood_use_weights else None)

        pred_xgb_val = np.asarray(model_xgb.predict(x_val_in_base), dtype=float)
        pred_xgb_test = np.asarray(model_xgb.predict(x_test_in_base), dtype=float)
        pred_cat_val = np.asarray(model_cat.predict(x_val_in_base), dtype=float)
        pred_cat_test = np.asarray(model_cat.predict(x_test_in_base), dtype=float)

        # Blend chosen on validation with an intercept to reduce sensitivity:
        # y - xgb ≈ alpha*(cat - xgb) + bias
        d_val = pred_cat_val - pred_xgb_val
        r_val = (y_val - pred_xgb_val).astype(float)
        A = np.stack([d_val, np.ones_like(d_val)], axis=1)
        coef, *_ = np.linalg.lstsq(A, r_val, rcond=None)
        blend_alpha = float(np.clip(float(coef[0]), 0.0, 1.0))
        blend_bias = float(coef[1])
        pred_in_val = pred_xgb_val + blend_alpha * d_val + blend_bias
        pred_in_test = pred_xgb_test + blend_alpha * (pred_cat_test - pred_xgb_test) + blend_bias

        pred_ood_val = np.asarray(model_ood.predict(x_val_ood), dtype=float)
        pred_ood_test = np.asarray(model_ood.predict(x_test_ood), dtype=float)

        t_tol = float(gate_cfg.get("t_tolerance_k", 0.0))
        if t_tol < 0:
            raise ValueError("dualfeat_range_gated_catboost_xgb_ridge.t_tolerance_k must be >= 0")

        fit_idx = np.concatenate([split.train, split.val])
        t_fit = df.iloc[fit_idx]["T"].to_numpy(dtype=float)
        t_min = float(np.min(t_fit))
        t_max = float(np.max(t_fit))
        t_val = df.iloc[split.val]["T"].to_numpy(dtype=float)
        t_test = df.iloc[split.test]["T"].to_numpy(dtype=float)
        val_ood_mask = (t_val < (t_min - t_tol)) | (t_val > (t_max + t_tol))
        test_ood_mask = (t_test < (t_min - t_tol)) | (t_test > (t_max + t_tol))

        yhat_val = np.where(val_ood_mask, pred_ood_val, pred_in_val)
        yhat_test = np.where(test_ood_mask, pred_ood_test, pred_in_test)

        model_artifact = {
            "type": model_type,
            "in_range": {"xgb": model_xgb, "catboost": model_cat, "alpha": blend_alpha, "bias": blend_bias},
            "ood": model_ood,
            "gate": "temperature_trainval_range",
            "t_train_min": t_min,
            "t_train_max": t_max,
            "t_tolerance_k": t_tol,
            "base_end": base_end,
            "in_range_cond_dim": in_range_cond_dim,
            "in_range_use_weights": in_range_use_weights,
            "ood_use_weights": ood_use_weights,
            "ood_featurize": feat_meta_ood,
        }
        model_meta = {
            "type": model_type,
            "in_range": {
                "xgb": {"type": "xgb", "params": xgb_params, "use_weights": in_range_use_weights},
                "catboost": {"type": "catboost", "params": cat_params, "use_weights": in_range_use_weights},
                "alpha": blend_alpha,
                "bias": blend_bias,
                "featurize": feat_meta,
            },
            "ood": {"type": "ridge", "params": ridge_params, "use_weights": ood_use_weights, "featurize": feat_meta_ood},
            "gate": {"type": "temperature_trainval_range", "t_train_min": t_min, "t_train_max": t_max, "t_tolerance_k": t_tol},
            "in_range_cond_dim": in_range_cond_dim,
        }
    elif model_type == "dualfeat_range_gated_catboost_ridge":
        ridge_params = dict(model_cfg.get("ridge", {}))
        ridge_params["seed"] = run_cfg.seed
        cat_params = dict(model_cfg.get("catboost", {}))
        cat_params["seed"] = run_cfg.seed

        gate_cfg = dict(model_cfg.get("dualfeat_range_gated_catboost_ridge", {}))
        in_range_use_weights = bool(gate_cfg.get("in_range_use_weights", False))
        ood_use_weights = bool(gate_cfg.get("ood_use_weights", True))
        in_range_cond_dim = gate_cfg.get("in_range_cond_dim", None)
        t_tol = float(gate_cfg.get("t_tolerance_k", 0.0))
        if t_tol < 0:
            raise ValueError("dualfeat_range_gated_catboost_ridge.t_tolerance_k must be >= 0")

        ood_feat_cfg = dict(gate_cfg.get("ood_featurize", {}))
        ood_feature_type = str(ood_feat_cfg.get("type", feature_type)).strip()
        ood_include_conditions = bool(ood_feat_cfg.get("include_conditions", include_conditions))
        ood_condition_features = str(ood_feat_cfg.get("condition_features", condition_features)).strip()
        ood_interaction_features = str(ood_feat_cfg.get("interaction_features", interaction_features)).strip()
        ood_mcfg_raw = ood_feat_cfg.get("morgan_fp", mcfg_raw)
        ood_mcfg = MorganFpConfig(
            radius=int(ood_mcfg_raw.get("radius", mcfg.radius)), n_bits=int(ood_mcfg_raw.get("n_bits", mcfg.n_bits))
        )

        x_ood_all, feat_meta_ood = featurize(
            df,
            feature_type=ood_feature_type,
            morgan=ood_mcfg,
            include_conditions=ood_include_conditions,
            condition_features=ood_condition_features,
            interaction_features=ood_interaction_features,
        )

        n_struct_in = int(feat_meta.get("n_struct", x_train.shape[1]))
        n_cond_in = int(feat_meta.get("n_cond", 0))
        if in_range_cond_dim is None:
            base_end = n_struct_in + n_cond_in
            in_range_cond_dim = n_cond_in
        else:
            in_range_cond_dim = int(in_range_cond_dim)
            if in_range_cond_dim < 0:
                raise ValueError("dualfeat_range_gated_catboost_ridge.in_range_cond_dim must be >= 0")
            if in_range_cond_dim > n_cond_in:
                raise ValueError("dualfeat_range_gated_catboost_ridge.in_range_cond_dim cannot exceed featurize.n_cond")
            base_end = n_struct_in + in_range_cond_dim
        if base_end <= 0 or base_end > x_train.shape[1]:
            raise ValueError("dualfeat_range_gated_catboost_ridge requires structure (+ optional condition) features")

        x_train_in_base = x_train[:, :base_end]
        x_val_in_base = x_val[:, :base_end]
        x_test_in_base = x_test[:, :base_end]
        x_train_ood = x_ood_all[split.train]
        x_val_ood = x_ood_all[split.val]
        x_test_ood = x_ood_all[split.test]

        model_in = build_model(ModelSpec(model_type="catboost", params=cat_params))
        model_ood = build_model(ModelSpec(model_type="ridge", params=ridge_params))

        _fit_catboost_regressor(
            model_in,
            x_train=x_train_in_base,
            y_train=y_train,
            x_val=x_val_in_base,
            y_val=y_val,
            w_train=w_train if in_range_use_weights else None,
            w_val=w_val if in_range_use_weights else None,
        )
        _fit_estimator_with_optional_sample_weight(model_ood, x_train_ood, y_train, w_train if ood_use_weights else None)

        pred_in_val = np.asarray(model_in.predict(x_val_in_base), dtype=float)
        pred_in_test = np.asarray(model_in.predict(x_test_in_base), dtype=float)
        pred_ood_val = np.asarray(model_ood.predict(x_val_ood), dtype=float)
        pred_ood_test = np.asarray(model_ood.predict(x_test_ood), dtype=float)

        fit_idx = np.concatenate([split.train, split.val])
        t_fit = df.iloc[fit_idx]["T"].to_numpy(dtype=float)
        t_min = float(np.min(t_fit))
        t_max = float(np.max(t_fit))
        t_val = df.iloc[split.val]["T"].to_numpy(dtype=float)
        t_test = df.iloc[split.test]["T"].to_numpy(dtype=float)
        val_ood_mask = (t_val < (t_min - t_tol)) | (t_val > (t_max + t_tol))
        test_ood_mask = (t_test < (t_min - t_tol)) | (t_test > (t_max + t_tol))

        yhat_val = np.where(val_ood_mask, pred_ood_val, pred_in_val)
        yhat_test = np.where(test_ood_mask, pred_ood_test, pred_in_test)

        model_artifact = {
            "type": model_type,
            "in_range": model_in,
            "ood": model_ood,
            "gate": "temperature_trainval_range",
            "t_train_min": t_min,
            "t_train_max": t_max,
            "t_tolerance_k": t_tol,
            "base_end": base_end,
            "in_range_cond_dim": in_range_cond_dim,
            "in_range_use_weights": in_range_use_weights,
            "ood_use_weights": ood_use_weights,
            "ood_featurize": feat_meta_ood,
        }
        model_meta = {
            "type": model_type,
            "in_range": {"type": "catboost", "params": cat_params, "use_weights": in_range_use_weights, "featurize": feat_meta},
            "ood": {"type": "ridge", "params": ridge_params, "use_weights": ood_use_weights, "featurize": feat_meta_ood},
            "gate": {"type": "temperature_trainval_range", "t_train_min": t_min, "t_train_max": t_max, "t_tolerance_k": t_tol},
            "in_range_cond_dim": in_range_cond_dim,
        }
    elif model_type == "dualfeat_range_gated_catboost_deepres_ridge":
        ridge_params = dict(model_cfg.get("ridge", {}))
        ridge_params["seed"] = run_cfg.seed
        cat_params = dict(model_cfg.get("catboost", {}))
        cat_params["seed"] = run_cfg.seed

        gate_cfg = dict(model_cfg.get("dualfeat_range_gated_catboost_deepres_ridge", {}))
        in_range_use_weights = bool(gate_cfg.get("in_range_use_weights", False))
        ood_use_weights = bool(gate_cfg.get("ood_use_weights", True))
        in_range_cond_dim = gate_cfg.get("in_range_cond_dim", None)
        t_tol = float(gate_cfg.get("t_tolerance_k", 0.0))
        if t_tol < 0:
            raise ValueError("dualfeat_range_gated_catboost_deepres_ridge.t_tolerance_k must be >= 0")
        residual_alpha_max = float(gate_cfg.get("residual_alpha_max", 1.0))
        if residual_alpha_max <= 0:
            raise ValueError("dualfeat_range_gated_catboost_deepres_ridge.residual_alpha_max must be > 0")

        ood_feat_cfg = dict(gate_cfg.get("ood_featurize", {}))
        ood_feature_type = str(ood_feat_cfg.get("type", feature_type)).strip()
        ood_include_conditions = bool(ood_feat_cfg.get("include_conditions", include_conditions))
        ood_condition_features = str(ood_feat_cfg.get("condition_features", condition_features)).strip()
        ood_interaction_features = str(ood_feat_cfg.get("interaction_features", interaction_features)).strip()
        ood_mcfg_raw = ood_feat_cfg.get("morgan_fp", mcfg_raw)
        ood_mcfg = MorganFpConfig(
            radius=int(ood_mcfg_raw.get("radius", mcfg.radius)), n_bits=int(ood_mcfg_raw.get("n_bits", mcfg.n_bits))
        )

        x_ood_all, feat_meta_ood = featurize(
            df,
            feature_type=ood_feature_type,
            morgan=ood_mcfg,
            include_conditions=ood_include_conditions,
            condition_features=ood_condition_features,
            interaction_features=ood_interaction_features,
        )

        n_struct_in = int(feat_meta.get("n_struct", x_train.shape[1]))
        n_cond_in = int(feat_meta.get("n_cond", 0))
        if in_range_cond_dim is None:
            base_end = n_struct_in + n_cond_in
            in_range_cond_dim = n_cond_in
        else:
            in_range_cond_dim = int(in_range_cond_dim)
            if in_range_cond_dim < 0:
                raise ValueError("dualfeat_range_gated_catboost_deepres_ridge.in_range_cond_dim must be >= 0")
            if in_range_cond_dim > n_cond_in:
                raise ValueError("dualfeat_range_gated_catboost_deepres_ridge.in_range_cond_dim cannot exceed featurize.n_cond")
            base_end = n_struct_in + in_range_cond_dim
        if base_end <= 0 or base_end > x_train.shape[1]:
            raise ValueError("dualfeat_range_gated_catboost_deepres_ridge requires structure (+ optional condition) features")

        x_train_in_base = x_train[:, :base_end]
        x_val_in_base = x_val[:, :base_end]
        x_test_in_base = x_test[:, :base_end]
        x_train_ood = x_ood_all[split.train]
        x_val_ood = x_ood_all[split.val]
        x_test_ood = x_ood_all[split.test]

        model_in = build_model(ModelSpec(model_type="catboost", params=cat_params))
        model_ood = build_model(ModelSpec(model_type="ridge", params=ridge_params))

        _fit_catboost_regressor(
            model_in,
            x_train=x_train_in_base,
            y_train=y_train,
            x_val=x_val_in_base,
            y_val=y_val,
            w_train=w_train if in_range_use_weights else None,
            w_val=w_val if in_range_use_weights else None,
        )
        pred_in_train = np.asarray(model_in.predict(x_train_in_base), dtype=float)
        pred_in_val = np.asarray(model_in.predict(x_val_in_base), dtype=float)
        pred_in_test = np.asarray(model_in.predict(x_test_in_base), dtype=float)

        deep_params = dict(model_cfg.get("np_film_mlp", {}))
        deep_params["seed"] = run_cfg.seed
        deep_params.setdefault("n_struct", n_struct_in)
        deep_params.setdefault("n_cond", in_range_cond_dim)
        model_residual = build_model(ModelSpec(model_type="np_film_mlp", params=deep_params))

        y_train_res = y_train - pred_in_train
        y_val_res = y_val - pred_in_val
        _fit_numpy_regressor(
            model_residual,
            x_train=x_train_in_base,
            y_train=y_train_res,
            x_val=x_val_in_base,
            y_val=y_val_res,
            w_train=w_train if in_range_use_weights else None,
            w_val=w_val if in_range_use_weights else None,
        )
        pred_res_val = np.asarray(model_residual.predict(x_val_in_base), dtype=float)
        pred_res_test = np.asarray(model_residual.predict(x_test_in_base), dtype=float)
        num = float(np.dot(pred_res_val, (y_val - pred_in_val)))
        den = float(np.dot(pred_res_val, pred_res_val)) + 1e-12
        residual_alpha = float(np.clip(num / den, 0.0, residual_alpha_max))
        pred_in_val = pred_in_val + residual_alpha * pred_res_val
        pred_in_test = pred_in_test + residual_alpha * pred_res_test

        _fit_estimator_with_optional_sample_weight(model_ood, x_train_ood, y_train, w_train if ood_use_weights else None)
        pred_ood_val = np.asarray(model_ood.predict(x_val_ood), dtype=float)
        pred_ood_test = np.asarray(model_ood.predict(x_test_ood), dtype=float)

        fit_idx = np.concatenate([split.train, split.val])
        t_fit = df.iloc[fit_idx]["T"].to_numpy(dtype=float)
        t_min = float(np.min(t_fit))
        t_max = float(np.max(t_fit))
        t_val = df.iloc[split.val]["T"].to_numpy(dtype=float)
        t_test = df.iloc[split.test]["T"].to_numpy(dtype=float)
        val_ood_mask = (t_val < (t_min - t_tol)) | (t_val > (t_max + t_tol))
        test_ood_mask = (t_test < (t_min - t_tol)) | (t_test > (t_max + t_tol))

        yhat_val = np.where(val_ood_mask, pred_ood_val, pred_in_val)
        yhat_test = np.where(test_ood_mask, pred_ood_test, pred_in_test)

        model_artifact = {
            "type": model_type,
            "in_range": model_in,
            "residual": model_residual,
            "residual_alpha": residual_alpha,
            "residual_alpha_max": residual_alpha_max,
            "ood": model_ood,
            "gate": "temperature_trainval_range",
            "t_train_min": t_min,
            "t_train_max": t_max,
            "t_tolerance_k": t_tol,
            "base_end": base_end,
            "in_range_cond_dim": in_range_cond_dim,
            "in_range_use_weights": in_range_use_weights,
            "ood_use_weights": ood_use_weights,
            "ood_featurize": feat_meta_ood,
        }
        model_meta = {
            "type": model_type,
            "in_range": {"type": "catboost", "params": cat_params, "use_weights": in_range_use_weights, "featurize": feat_meta},
            "residual": {
                "type": "np_film_mlp",
                "params": deep_params,
                "use_weights": in_range_use_weights,
                "alpha": residual_alpha,
                "alpha_max": residual_alpha_max,
            },
            "ood": {"type": "ridge", "params": ridge_params, "use_weights": ood_use_weights, "featurize": feat_meta_ood},
            "gate": {"type": "temperature_trainval_range", "t_train_min": t_min, "t_train_max": t_max, "t_tolerance_k": t_tol},
            "in_range_cond_dim": in_range_cond_dim,
        }
    elif model_type == "dualfeat_range_gated_xgb_deepres_ridge":
        ridge_params = dict(model_cfg.get("ridge", {}))
        ridge_params["seed"] = run_cfg.seed
        xgb_params = dict(model_cfg.get("xgb", {}))
        xgb_params["seed"] = run_cfg.seed

        gate_cfg = dict(model_cfg.get("dualfeat_range_gated_xgb_deepres_ridge", {}))
        in_range_use_weights = bool(gate_cfg.get("in_range_use_weights", False))
        ood_use_weights = bool(gate_cfg.get("ood_use_weights", True))
        in_range_cond_dim = gate_cfg.get("in_range_cond_dim", None)
        residual_alpha_max = float(gate_cfg.get("residual_alpha_max", 1.0))
        if residual_alpha_max <= 0:
            raise ValueError("dualfeat_range_gated_xgb_deepres_ridge.residual_alpha_max must be > 0")

        ood_feat_cfg = dict(gate_cfg.get("ood_featurize", {}))
        ood_feature_type = str(ood_feat_cfg.get("type", feature_type)).strip()
        ood_include_conditions = bool(ood_feat_cfg.get("include_conditions", include_conditions))
        ood_condition_features = str(ood_feat_cfg.get("condition_features", condition_features)).strip()
        ood_interaction_features = str(ood_feat_cfg.get("interaction_features", interaction_features)).strip()
        ood_mcfg_raw = ood_feat_cfg.get("morgan_fp", mcfg_raw)
        ood_mcfg = MorganFpConfig(
            radius=int(ood_mcfg_raw.get("radius", mcfg.radius)), n_bits=int(ood_mcfg_raw.get("n_bits", mcfg.n_bits))
        )

        x_ood_all, feat_meta_ood = featurize(
            df,
            feature_type=ood_feature_type,
            morgan=ood_mcfg,
            include_conditions=ood_include_conditions,
            condition_features=ood_condition_features,
            interaction_features=ood_interaction_features,
        )

        x_train_in, y_train_in = x_train, y_train
        x_val_in, y_val_in = x_val, y_val
        x_test_in, y_test_in = x_test, y_test

        x_train_ood, y_train_ood = x_ood_all[split.train], y_train
        x_val_ood, y_val_ood = x_ood_all[split.val], y_val
        x_test_ood, y_test_ood = x_ood_all[split.test], y_test

        n_struct_in = int(feat_meta.get("n_struct", x_train_in.shape[1]))
        n_cond_in = int(feat_meta.get("n_cond", 0))
        if in_range_cond_dim is None:
            base_end = n_struct_in + n_cond_in
            in_range_cond_dim = n_cond_in
        else:
            in_range_cond_dim = int(in_range_cond_dim)
            if in_range_cond_dim < 0:
                raise ValueError("dualfeat_range_gated_xgb_deepres_ridge.in_range_cond_dim must be >= 0")
            if in_range_cond_dim > n_cond_in:
                raise ValueError("dualfeat_range_gated_xgb_deepres_ridge.in_range_cond_dim cannot exceed featurize.n_cond")
            base_end = n_struct_in + in_range_cond_dim
        if base_end <= 0 or base_end > x_train_in.shape[1]:
            raise ValueError("dualfeat_range_gated_xgb_deepres_ridge requires structure (+ optional condition) features")

        x_train_in_base = x_train_in[:, :base_end]
        x_val_in_base = x_val_in[:, :base_end]
        x_test_in_base = x_test_in[:, :base_end]

        model_in = build_model(ModelSpec(model_type="xgb", params=xgb_params))
        model_ood = build_model(ModelSpec(model_type="ridge", params=ridge_params))

        _fit_xgb_regressor(
            model_in,
            x_train=x_train_in_base,
            y_train=y_train_in,
            x_val=x_val_in_base,
            y_val=y_val_in,
            w_train=w_train if in_range_use_weights else None,
            w_val=w_val if in_range_use_weights else None,
        )
        _fit_estimator_with_optional_sample_weight(model_ood, x_train_ood, y_train_ood, w_train if ood_use_weights else None)

        pred_in_train = np.asarray(model_in.predict(x_train_in_base), dtype=float)
        pred_in_val = np.asarray(model_in.predict(x_val_in_base), dtype=float)
        pred_in_test = np.asarray(model_in.predict(x_test_in_base), dtype=float)

        deep_params = dict(model_cfg.get("np_film_mlp", {}))
        deep_params["seed"] = run_cfg.seed
        deep_params.setdefault("n_struct", n_struct_in)
        deep_params.setdefault("n_cond", in_range_cond_dim)
        model_residual = build_model(ModelSpec(model_type="np_film_mlp", params=deep_params))

        y_train_res = y_train_in - pred_in_train
        y_val_res = y_val_in - pred_in_val
        _fit_numpy_regressor(
            model_residual,
            x_train=x_train_in_base,
            y_train=y_train_res,
            x_val=x_val_in_base,
            y_val=y_val_res,
            w_train=w_train if in_range_use_weights else None,
            w_val=w_val if in_range_use_weights else None,
        )

        pred_res_val = np.asarray(model_residual.predict(x_val_in_base), dtype=float)
        pred_res_test = np.asarray(model_residual.predict(x_test_in_base), dtype=float)

        num = float(np.dot(pred_res_val, (y_val_in - pred_in_val)))
        den = float(np.dot(pred_res_val, pred_res_val)) + 1e-12
        residual_alpha = float(np.clip(num / den, 0.0, residual_alpha_max))
        pred_in_val = pred_in_val + residual_alpha * pred_res_val
        pred_in_test = pred_in_test + residual_alpha * pred_res_test

        pred_ood_val = np.asarray(model_ood.predict(x_val_ood), dtype=float)
        pred_ood_test = np.asarray(model_ood.predict(x_test_ood), dtype=float)

        fit_idx = np.concatenate([split.train, split.val])
        t_fit = df.iloc[fit_idx]["T"].to_numpy(dtype=float)
        t_min = float(np.min(t_fit))
        t_max = float(np.max(t_fit))
        t_val = df.iloc[split.val]["T"].to_numpy(dtype=float)
        t_test = df.iloc[split.test]["T"].to_numpy(dtype=float)
        val_ood_mask = (t_val < t_min) | (t_val > t_max)
        test_ood_mask = (t_test < t_min) | (t_test > t_max)

        yhat_val = np.where(val_ood_mask, pred_ood_val, pred_in_val)
        yhat_test = np.where(test_ood_mask, pred_ood_test, pred_in_test)

        model_artifact = {
            "type": model_type,
            "in_range": model_in,
            "residual": model_residual,
            "ood": model_ood,
            "gate": "temperature_trainval_range",
            "t_train_min": t_min,
            "t_train_max": t_max,
            "base_end": base_end,
            "in_range_cond_dim": in_range_cond_dim,
            "residual_alpha": residual_alpha,
            "residual_alpha_max": residual_alpha_max,
            "in_range_use_weights": in_range_use_weights,
            "ood_use_weights": ood_use_weights,
            "ood_featurize": feat_meta_ood,
        }
        model_meta = {
            "type": model_type,
            "in_range": {"type": "xgb", "params": xgb_params, "use_weights": in_range_use_weights, "featurize": feat_meta},
            "residual": {
                "type": "np_film_mlp",
                "params": deep_params,
                "use_weights": in_range_use_weights,
                "alpha": residual_alpha,
                "alpha_max": residual_alpha_max,
                "featurize": feat_meta,
            },
            "ood": {"type": "ridge", "params": ridge_params, "use_weights": ood_use_weights, "featurize": feat_meta_ood},
            "gate": {"type": "temperature_trainval_range", "t_train_min": t_min, "t_train_max": t_max},
            "in_range_cond_dim": in_range_cond_dim,
        }
    elif model_type == "dual_gated_xgb_ridge":
        ridge_params = dict(model_cfg.get("ridge", {}))
        ridge_params["seed"] = run_cfg.seed

        xgb_seen_params = dict(model_cfg.get("xgb_seen", model_cfg.get("xgb", {})))
        xgb_unseen_params = dict(model_cfg.get("xgb_unseen", model_cfg.get("xgb", {})))
        xgb_seen_params["seed"] = run_cfg.seed
        xgb_unseen_params["seed"] = run_cfg.seed

        gate_cfg = dict(model_cfg.get("dual_gated_xgb_ridge", {}))
        in_range_use_weights = bool(gate_cfg.get("in_range_use_weights", False))
        ood_use_weights = bool(gate_cfg.get("ood_use_weights", True))
        in_range_cond_dim = gate_cfg.get("in_range_cond_dim", None)
        seen_scope = str(gate_cfg.get("seen_feature_scope", "all")).strip().lower()
        unseen_scope = str(gate_cfg.get("unseen_feature_scope", "base")).strip().lower()
        scaffold_gate = str(gate_cfg.get("scaffold_gate", "train_scaffolds")).strip().lower()
        if scaffold_gate != "train_scaffolds":
            raise ValueError("dual_gated_xgb_ridge.scaffold_gate must be 'train_scaffolds'")

        n_struct = int(feat_meta.get("n_struct", x_all.shape[1]))
        n_cond = int(feat_meta.get("n_cond", 0))
        if in_range_cond_dim is None:
            base_end = n_struct + n_cond
        else:
            in_range_cond_dim = int(in_range_cond_dim)
            if in_range_cond_dim < 0:
                raise ValueError("dual_gated_xgb_ridge.in_range_cond_dim must be >= 0")
            if in_range_cond_dim > n_cond:
                raise ValueError("dual_gated_xgb_ridge.in_range_cond_dim cannot exceed featurize.n_cond")
            base_end = n_struct + in_range_cond_dim

        def _select_scope(x: np.ndarray, scope: str) -> np.ndarray:
            if scope == "all":
                return x
            if scope == "base":
                if base_end <= 0 or base_end > x.shape[1]:
                    raise ValueError("dual_gated_xgb_ridge base scope requires valid base_end")
                return x[:, :base_end]
            raise ValueError("dual_gated_xgb_ridge feature scope must be 'all' or 'base'")

        x_train_seen = _select_scope(x_train, seen_scope)
        x_val_seen = _select_scope(x_val, seen_scope)
        x_test_seen = _select_scope(x_test, seen_scope)
        x_train_unseen = _select_scope(x_train, unseen_scope)
        x_val_unseen = _select_scope(x_val, unseen_scope)
        x_test_unseen = _select_scope(x_test, unseen_scope)

        model_seen = build_model(ModelSpec(model_type="xgb", params=xgb_seen_params))
        model_unseen = build_model(ModelSpec(model_type="xgb", params=xgb_unseen_params))
        model_ood = build_model(ModelSpec(model_type="ridge", params=ridge_params))

        _fit_xgb_regressor(
            model_seen,
            x_train=x_train_seen,
            y_train=y_train,
            x_val=x_val_seen,
            y_val=y_val,
            w_train=w_train if in_range_use_weights else None,
            w_val=w_val if in_range_use_weights else None,
        )
        _fit_xgb_regressor(
            model_unseen,
            x_train=x_train_unseen,
            y_train=y_train,
            x_val=x_val_unseen,
            y_val=y_val,
            w_train=w_train if in_range_use_weights else None,
            w_val=w_val if in_range_use_weights else None,
        )
        _fit_estimator_with_optional_sample_weight(model_ood, x_train, y_train, w_train if ood_use_weights else None)

        pred_seen_val = np.asarray(model_seen.predict(x_val_seen), dtype=float)
        pred_seen_test = np.asarray(model_seen.predict(x_test_seen), dtype=float)
        pred_unseen_val = np.asarray(model_unseen.predict(x_val_unseen), dtype=float)
        pred_unseen_test = np.asarray(model_unseen.predict(x_test_unseen), dtype=float)
        pred_ood_val = np.asarray(model_ood.predict(x_val), dtype=float)
        pred_ood_test = np.asarray(model_ood.predict(x_test), dtype=float)

        fit_idx = np.concatenate([split.train, split.val])
        t_fit = df.iloc[fit_idx]["T"].to_numpy(dtype=float)
        t_min = float(np.min(t_fit))
        t_max = float(np.max(t_fit))
        t_val = df.iloc[split.val]["T"].to_numpy(dtype=float)
        t_test = df.iloc[split.test]["T"].to_numpy(dtype=float)
        val_temp_ood = (t_val < t_min) | (t_val > t_max)
        test_temp_ood = (t_test < t_min) | (t_test > t_max)

        scaffolds_all = df["smiles_canon"].astype(str).map(_murcko_scaffold).to_numpy()
        train_scaffolds = set(scaffolds_all[split.train].tolist())
        val_seen_scaf = np.array([s in train_scaffolds for s in scaffolds_all[split.val]], dtype=bool)
        test_seen_scaf = np.array([s in train_scaffolds for s in scaffolds_all[split.test]], dtype=bool)

        yhat_val = np.where(val_temp_ood, pred_ood_val, np.where(val_seen_scaf, pred_seen_val, pred_unseen_val))
        yhat_test = np.where(test_temp_ood, pred_ood_test, np.where(test_seen_scaf, pred_seen_test, pred_unseen_test))

        model_artifact = {
            "type": model_type,
            "seen": model_seen,
            "unseen": model_unseen,
            "ood": model_ood,
            "gates": {
                "temperature": {"type": "temperature_trainval_range", "t_train_min": t_min, "t_train_max": t_max},
                "scaffold": {"type": scaffold_gate, "n_train_scaffolds": len(train_scaffolds)},
            },
            "feature_scopes": {"seen": seen_scope, "unseen": unseen_scope, "base_end": base_end},
            "in_range_cond_dim": in_range_cond_dim,
            "in_range_use_weights": in_range_use_weights,
            "ood_use_weights": ood_use_weights,
        }
        model_meta = {
            "type": model_type,
            "seen": {"type": "xgb", "params": xgb_seen_params, "feature_scope": seen_scope, "use_weights": in_range_use_weights},
            "unseen": {
                "type": "xgb",
                "params": xgb_unseen_params,
                "feature_scope": unseen_scope,
                "use_weights": in_range_use_weights,
            },
            "ood": {"type": "ridge", "params": ridge_params, "use_weights": ood_use_weights},
            "gates": {
                "temperature": {"type": "temperature_trainval_range", "t_train_min": t_min, "t_train_max": t_max},
                "scaffold": {"type": scaffold_gate, "n_train_scaffolds": len(train_scaffolds)},
            },
            "feature_scopes": {"base_end": base_end},
            "in_range_cond_dim": in_range_cond_dim,
        }
    elif model_type == "dual_gated_deep_xgb_ridge":
        ridge_params = dict(model_cfg.get("ridge", {}))
        ridge_params["seed"] = run_cfg.seed

        xgb_unseen_params = dict(model_cfg.get("xgb_unseen", model_cfg.get("xgb", {})))
        xgb_unseen_params["seed"] = run_cfg.seed

        gate_cfg = dict(model_cfg.get("dual_gated_deep_xgb_ridge", {}))
        in_range_use_weights = bool(gate_cfg.get("in_range_use_weights", False))
        ood_use_weights = bool(gate_cfg.get("ood_use_weights", True))
        in_range_cond_dim = gate_cfg.get("in_range_cond_dim", None)
        unseen_scope = str(gate_cfg.get("unseen_feature_scope", "base")).strip().lower()
        scaffold_gate = str(gate_cfg.get("scaffold_gate", "train_scaffolds")).strip().lower()
        if scaffold_gate != "train_scaffolds":
            raise ValueError("dual_gated_deep_xgb_ridge.scaffold_gate must be 'train_scaffolds'")

        n_struct = int(feat_meta.get("n_struct", x_all.shape[1]))
        n_cond = int(feat_meta.get("n_cond", 0))
        if in_range_cond_dim is None:
            base_end = n_struct + n_cond
            in_range_cond_dim = n_cond
        else:
            in_range_cond_dim = int(in_range_cond_dim)
            if in_range_cond_dim < 0:
                raise ValueError("dual_gated_deep_xgb_ridge.in_range_cond_dim must be >= 0")
            if in_range_cond_dim > n_cond:
                raise ValueError("dual_gated_deep_xgb_ridge.in_range_cond_dim cannot exceed featurize.n_cond")
            base_end = n_struct + in_range_cond_dim

        def _select_scope(x: np.ndarray, scope: str) -> np.ndarray:
            if scope == "all":
                return x
            if scope == "base":
                if base_end <= 0 or base_end > x.shape[1]:
                    raise ValueError("dual_gated_deep_xgb_ridge base scope requires valid base_end")
                return x[:, :base_end]
            raise ValueError("dual_gated_deep_xgb_ridge feature scope must be 'all' or 'base'")

        x_train_base = x_train[:, :base_end]
        x_val_base = x_val[:, :base_end]
        x_test_base = x_test[:, :base_end]
        x_train_unseen = _select_scope(x_train, unseen_scope)
        x_val_unseen = _select_scope(x_val, unseen_scope)
        x_test_unseen = _select_scope(x_test, unseen_scope)

        deep_params = dict(model_cfg.get("np_film_mlp", {}))
        deep_params["seed"] = run_cfg.seed
        deep_params.setdefault("n_struct", n_struct)
        deep_params.setdefault("n_cond", in_range_cond_dim)
        model_seen = build_model(ModelSpec(model_type="np_film_mlp", params=deep_params))
        model_unseen = build_model(ModelSpec(model_type="xgb", params=xgb_unseen_params))
        model_ood = build_model(ModelSpec(model_type="ridge", params=ridge_params))

        _fit_numpy_regressor(
            model_seen,
            x_train=x_train_base,
            y_train=y_train,
            x_val=x_val_base,
            y_val=y_val,
            w_train=w_train if in_range_use_weights else None,
            w_val=w_val if in_range_use_weights else None,
        )
        _fit_xgb_regressor(
            model_unseen,
            x_train=x_train_unseen,
            y_train=y_train,
            x_val=x_val_unseen,
            y_val=y_val,
            w_train=w_train if in_range_use_weights else None,
            w_val=w_val if in_range_use_weights else None,
        )
        _fit_estimator_with_optional_sample_weight(model_ood, x_train, y_train, w_train if ood_use_weights else None)

        pred_seen_val = np.asarray(model_seen.predict(x_val_base), dtype=float)
        pred_seen_test = np.asarray(model_seen.predict(x_test_base), dtype=float)
        pred_unseen_val = np.asarray(model_unseen.predict(x_val_unseen), dtype=float)
        pred_unseen_test = np.asarray(model_unseen.predict(x_test_unseen), dtype=float)
        pred_ood_val = np.asarray(model_ood.predict(x_val), dtype=float)
        pred_ood_test = np.asarray(model_ood.predict(x_test), dtype=float)

        fit_idx = np.concatenate([split.train, split.val])
        t_fit = df.iloc[fit_idx]["T"].to_numpy(dtype=float)
        t_min = float(np.min(t_fit))
        t_max = float(np.max(t_fit))
        t_val = df.iloc[split.val]["T"].to_numpy(dtype=float)
        t_test = df.iloc[split.test]["T"].to_numpy(dtype=float)
        val_temp_ood = (t_val < t_min) | (t_val > t_max)
        test_temp_ood = (t_test < t_min) | (t_test > t_max)

        scaffolds_all = df["smiles_canon"].astype(str).map(_murcko_scaffold).to_numpy()
        train_scaffolds = set(scaffolds_all[split.train].tolist())
        val_seen_scaf = np.array([s in train_scaffolds for s in scaffolds_all[split.val]], dtype=bool)
        test_seen_scaf = np.array([s in train_scaffolds for s in scaffolds_all[split.test]], dtype=bool)

        yhat_val = np.where(val_temp_ood, pred_ood_val, np.where(val_seen_scaf, pred_seen_val, pred_unseen_val))
        yhat_test = np.where(test_temp_ood, pred_ood_test, np.where(test_seen_scaf, pred_seen_test, pred_unseen_test))

        model_artifact = {
            "type": model_type,
            "seen": model_seen,
            "unseen": model_unseen,
            "ood": model_ood,
            "gates": {
                "temperature": {"type": "temperature_trainval_range", "t_train_min": t_min, "t_train_max": t_max},
                "scaffold": {"type": scaffold_gate, "n_train_scaffolds": len(train_scaffolds)},
            },
            "feature_scopes": {"unseen": unseen_scope, "base_end": base_end},
            "in_range_cond_dim": in_range_cond_dim,
            "in_range_use_weights": in_range_use_weights,
            "ood_use_weights": ood_use_weights,
        }
        model_meta = {
            "type": model_type,
            "seen": {"type": "np_film_mlp", "params": deep_params, "feature_scope": "base", "use_weights": in_range_use_weights},
            "unseen": {
                "type": "xgb",
                "params": xgb_unseen_params,
                "feature_scope": unseen_scope,
                "use_weights": in_range_use_weights,
            },
            "ood": {"type": "ridge", "params": ridge_params, "use_weights": ood_use_weights},
            "gates": {
                "temperature": {"type": "temperature_trainval_range", "t_train_min": t_min, "t_train_max": t_max},
                "scaffold": {"type": scaffold_gate, "n_train_scaffolds": len(train_scaffolds)},
            },
            "feature_scopes": {"base_end": base_end},
            "in_range_cond_dim": in_range_cond_dim,
        }
    elif model_type == "dual_gated_catboost_xgb_ridge":
        ridge_params = dict(model_cfg.get("ridge", {}))
        ridge_params["seed"] = run_cfg.seed

        cat_params = dict(model_cfg.get("catboost", {}))
        cat_params["seed"] = run_cfg.seed
        xgb_unseen_params = dict(model_cfg.get("xgb_unseen", model_cfg.get("xgb", {})))
        xgb_unseen_params["seed"] = run_cfg.seed

        gate_cfg = dict(model_cfg.get("dual_gated_catboost_xgb_ridge", {}))
        in_range_use_weights = bool(gate_cfg.get("in_range_use_weights", False))
        ood_use_weights = bool(gate_cfg.get("ood_use_weights", True))
        unseen_scope = str(gate_cfg.get("unseen_feature_scope", "all")).strip().lower()
        scaffold_gate = str(gate_cfg.get("scaffold_gate", "train_scaffolds")).strip().lower()
        if scaffold_gate != "train_scaffolds":
            raise ValueError("dual_gated_catboost_xgb_ridge.scaffold_gate must be 'train_scaffolds'")

        n_struct = int(feat_meta.get("n_struct", x_all.shape[1]))
        n_cond = int(feat_meta.get("n_cond", 0))
        base_end = n_struct + n_cond

        def _select_scope(x: np.ndarray, scope: str) -> np.ndarray:
            if scope == "all":
                return x
            if scope == "base":
                if base_end <= 0 or base_end > x.shape[1]:
                    raise ValueError("dual_gated_catboost_xgb_ridge base scope requires valid base_end")
                return x[:, :base_end]
            raise ValueError("dual_gated_catboost_xgb_ridge feature scope must be 'all' or 'base'")

        x_train_unseen = _select_scope(x_train, unseen_scope)
        x_val_unseen = _select_scope(x_val, unseen_scope)
        x_test_unseen = _select_scope(x_test, unseen_scope)

        model_seen = build_model(ModelSpec(model_type="catboost", params=cat_params))
        model_unseen = build_model(ModelSpec(model_type="xgb", params=xgb_unseen_params))
        model_ood = build_model(ModelSpec(model_type="ridge", params=ridge_params))

        _fit_catboost_regressor(
            model_seen,
            x_train=x_train,
            y_train=y_train,
            x_val=x_val,
            y_val=y_val,
            w_train=w_train if in_range_use_weights else None,
            w_val=w_val if in_range_use_weights else None,
        )
        _fit_xgb_regressor(
            model_unseen,
            x_train=x_train_unseen,
            y_train=y_train,
            x_val=x_val_unseen,
            y_val=y_val,
            w_train=w_train if in_range_use_weights else None,
            w_val=w_val if in_range_use_weights else None,
        )
        _fit_estimator_with_optional_sample_weight(model_ood, x_train, y_train, w_train if ood_use_weights else None)

        pred_seen_val = np.asarray(model_seen.predict(x_val), dtype=float)
        pred_seen_test = np.asarray(model_seen.predict(x_test), dtype=float)
        pred_unseen_val = np.asarray(model_unseen.predict(x_val_unseen), dtype=float)
        pred_unseen_test = np.asarray(model_unseen.predict(x_test_unseen), dtype=float)
        pred_ood_val = np.asarray(model_ood.predict(x_val), dtype=float)
        pred_ood_test = np.asarray(model_ood.predict(x_test), dtype=float)

        fit_idx = np.concatenate([split.train, split.val])
        t_fit = df.iloc[fit_idx]["T"].to_numpy(dtype=float)
        t_min = float(np.min(t_fit))
        t_max = float(np.max(t_fit))
        t_val = df.iloc[split.val]["T"].to_numpy(dtype=float)
        t_test = df.iloc[split.test]["T"].to_numpy(dtype=float)
        val_temp_ood = (t_val < t_min) | (t_val > t_max)
        test_temp_ood = (t_test < t_min) | (t_test > t_max)

        scaffolds_all = df["smiles_canon"].astype(str).map(_murcko_scaffold).to_numpy()
        train_scaffolds = set(scaffolds_all[split.train].tolist())
        val_seen_scaf = np.array([s in train_scaffolds for s in scaffolds_all[split.val]], dtype=bool)
        test_seen_scaf = np.array([s in train_scaffolds for s in scaffolds_all[split.test]], dtype=bool)

        yhat_val = np.where(val_temp_ood, pred_ood_val, np.where(val_seen_scaf, pred_seen_val, pred_unseen_val))
        yhat_test = np.where(test_temp_ood, pred_ood_test, np.where(test_seen_scaf, pred_seen_test, pred_unseen_test))

        model_artifact = {
            "type": model_type,
            "seen": model_seen,
            "unseen": model_unseen,
            "ood": model_ood,
            "gates": {
                "temperature": {"type": "temperature_trainval_range", "t_train_min": t_min, "t_train_max": t_max},
                "scaffold": {"type": scaffold_gate, "n_train_scaffolds": len(train_scaffolds)},
            },
            "feature_scopes": {"unseen": unseen_scope, "base_end": base_end},
            "in_range_use_weights": in_range_use_weights,
            "ood_use_weights": ood_use_weights,
        }
        model_meta = {
            "type": model_type,
            "seen": {"type": "catboost", "params": cat_params, "feature_scope": "all", "use_weights": in_range_use_weights},
            "unseen": {
                "type": "xgb",
                "params": xgb_unseen_params,
                "feature_scope": unseen_scope,
                "use_weights": in_range_use_weights,
            },
            "ood": {"type": "ridge", "params": ridge_params, "use_weights": ood_use_weights},
            "gates": {
                "temperature": {"type": "temperature_trainval_range", "t_train_min": t_min, "t_train_max": t_max},
                "scaffold": {"type": scaffold_gate, "n_train_scaffolds": len(train_scaffolds)},
            },
            "feature_scopes": {"base_end": base_end},
        }
    else:
        model_params = dict(model_cfg.get(model_type, {}))
        model_params["seed"] = run_cfg.seed
        if model_type in {"torch_film_mlp", "np_film_mlp"}:
            model_params.setdefault("n_struct", int(feat_meta.get("n_struct", x_all.shape[1])))
            model_params.setdefault("n_cond", int(feat_meta.get("n_cond", 0)))
        model = build_model(ModelSpec(model_type=model_type, params=model_params))

        if model_type == "xgb":
            _fit_xgb_regressor(
                model,
                x_train=x_train,
                y_train=y_train,
                x_val=x_val,
                y_val=y_val,
                w_train=w_train,
                w_val=w_val,
            )
        elif model_type == "catboost":
            _fit_catboost_regressor(
                model,
                x_train=x_train,
                y_train=y_train,
                x_val=x_val,
                y_val=y_val,
                w_train=w_train,
                w_val=w_val,
            )
        elif model_type.startswith("torch_"):
            _fit_torch_regressor(
                model,
                x_train=x_train,
                y_train=y_train,
                x_val=x_val,
                y_val=y_val,
                w_train=w_train,
                w_val=w_val,
            )
        elif model_type.startswith("np_"):
            _fit_numpy_regressor(
                model,
                x_train=x_train,
                y_train=y_train,
                x_val=x_val,
                y_val=y_val,
                w_train=w_train,
                w_val=w_val,
            )
        else:
            _fit_estimator_with_optional_sample_weight(model, x_train, y_train, w_train)

        yhat_val = np.asarray(model.predict(x_val), dtype=float)
        yhat_test = np.asarray(model.predict(x_test), dtype=float)
        model_artifact = model
        model_meta = {"type": model_type, "params": model_params}

    # Metric scale
    y_val_true = y_all_original[split.val]
    y_test_true = y_all_original[split.test]
    if log_target and eval_on_original:
        fit_idx = np.concatenate([split.train, split.val])
        y_fit_log = y_all[fit_idx]
        clip_low = float(np.min(y_fit_log) - 5.0)
        clip_high = float(np.max(y_fit_log) + 5.0)
        yhat_val_clip = np.clip(np.asarray(yhat_val, dtype=float), clip_low, clip_high)
        yhat_test_clip = np.clip(np.asarray(yhat_test, dtype=float), clip_low, clip_high)
        yhat_val_metric = np.exp(yhat_val_clip)
        yhat_test_metric = np.exp(yhat_test_clip)
    else:
        yhat_val_metric = np.asarray(yhat_val, dtype=float)
        yhat_test_metric = np.asarray(yhat_test, dtype=float)
        y_val_true = y_val
        y_test_true = y_test

    m_val = regression_metrics(y_val_true, yhat_val_metric)
    m_test = regression_metrics(y_test_true, yhat_test_metric)

    pred_df = df.iloc[split.test].copy()
    pred_df["y_true"] = y_test_true
    pred_df["yhat"] = yhat_test_metric
    pred_df["err"] = pred_df["yhat"] - pred_df["y_true"]
    pred_df["abs_err"] = np.abs(pred_df["err"])
    pred_df["T_bin"] = bin_series(pred_df["T"], bins=4).astype(str)
    pred_df["P_bin"] = bin_series(pred_df["P"], bins=4).astype(str)

    g_temp = grouped_metrics(pred_df, group_cols=["T_bin"])
    g_press = grouped_metrics(pred_df, group_cols=["P_bin"])

    metrics: dict[str, Any] = {
        "config_path": str(config_path) if config_path is not None else None,
        "data_path": str(data_path),
        "task_property": task_property,
        "n_total": int(len(df)),
        "split": {
            "type": split_type,
            "seed": run_cfg.seed,
            "n_train": int(len(split.train)),
            "n_val": int(len(split.val)),
            "n_test": int(len(split.test)),
        },
        "featurize": feat_meta,
        "target_transform": {"log_target": log_target, "eval_on_original_scale": eval_on_original},
        "dedup": {"enabled": dedup_enabled},
        "weights": {"type": weights_type, "epsilon": weights_eps, "clip_max": weights_clip_max},
        "model": model_meta,
        "val": {"mae": m_val.mae, "rmse": m_val.rmse, "r2": m_val.r2, "n": m_val.n},
        "test": {"mae": m_test.mae, "rmse": m_test.rmse, "r2": m_test.r2, "n": m_test.n},
    }

    (out_dir / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    pred_df.to_csv(out_dir / "predictions.csv", index=False, encoding="utf-8")
    g_temp.to_csv(out_dir / "grouped_T_bin.csv", index=False, encoding="utf-8")
    g_press.to_csv(out_dir / "grouped_P_bin.csv", index=False, encoding="utf-8")
    joblib.dump(model_artifact, out_dir / "model.joblib")

    return ExperimentResult(out_dir=out_dir, metrics=metrics)


def run_experiment(*, config_path: Path, override_out_dir: Path | None = None) -> ExperimentResult:
    raw = load_yaml(config_path)
    run_cfg: RunConfig = parse_run_config(raw)
    out_dir = override_out_dir or run_cfg.out_dir
    return run_experiment_from_raw(raw=raw, config_path=config_path, out_dir=out_dir)
