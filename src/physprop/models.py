from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.svm import SVR


class MeanRegressor(BaseEstimator, RegressorMixin):
    def __init__(self, strategy: str = "mean"):
        if strategy not in {"mean", "median"}:
            raise ValueError("strategy must be mean or median")
        self.strategy = strategy
        self.value_: float | None = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        y = np.asarray(y, dtype=float)
        if self.strategy == "mean":
            self.value_ = float(np.mean(y))
        else:
            self.value_ = float(np.median(y))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.value_ is None:
            raise RuntimeError("Model not fitted")
        return np.full((len(X),), self.value_, dtype=float)


@dataclass(frozen=True)
class ModelSpec:
    model_type: str
    params: dict[str, Any]


def build_model(spec: ModelSpec) -> BaseEstimator:
    t = spec.model_type
    p = spec.params

    if t == "mean":
        return MeanRegressor(strategy="mean")
    if t == "median":
        return MeanRegressor(strategy="median")

    if t == "ridge":
        alpha = float(p.get("alpha", 1.0))
        return Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=alpha))])

    if t == "svr_rbf":
        C = float(p.get("C", 10.0))
        gamma = p.get("gamma", "scale")
        epsilon = float(p.get("epsilon", 0.1))
        return Pipeline([("scaler", StandardScaler()), ("model", SVR(C=C, gamma=gamma, epsilon=epsilon))])

    if t == "rf":
        n_estimators = int(p.get("n_estimators", 500))
        min_samples_leaf = int(p.get("min_samples_leaf", 1))
        return RandomForestRegressor(
            n_estimators=n_estimators,
            min_samples_leaf=min_samples_leaf,
            random_state=int(p.get("seed", 0)),
            n_jobs=-1,
        )

    if t == "fp_mlp":
        hidden_layer_sizes = tuple(int(x) for x in p.get("hidden_layer_sizes", [512, 256]))
        alpha = float(p.get("alpha", 1e-4))
        max_iter = int(p.get("max_iter", 500))
        return Pipeline(
            [
                ("scaler", StandardScaler(with_mean=False)),
                (
                    "model",
                    MLPRegressor(
                        hidden_layer_sizes=hidden_layer_sizes,
                        alpha=alpha,
                        max_iter=max_iter,
                        random_state=int(p.get("seed", 0)),
                    ),
                ),
            ]
        )

    if t == "xgb":
        try:
            from xgboost import XGBRegressor
        except Exception as e:
            raise RuntimeError("xgboost is required for model type 'xgb'") from e

        early_stopping_rounds = p.get("early_stopping_rounds", None)
        if early_stopping_rounds is not None:
            early_stopping_rounds = int(early_stopping_rounds)

        return XGBRegressor(
            n_estimators=int(p.get("n_estimators", 2000)),
            learning_rate=float(p.get("learning_rate", 0.05)),
            max_depth=int(p.get("max_depth", 6)),
            min_child_weight=float(p.get("min_child_weight", 1.0)),
            subsample=float(p.get("subsample", 0.8)),
            colsample_bytree=float(p.get("colsample_bytree", 0.8)),
            reg_lambda=float(p.get("reg_lambda", 1.0)),
            reg_alpha=float(p.get("reg_alpha", 0.0)),
            gamma=float(p.get("gamma", 0.0)),
            objective=str(p.get("objective", "reg:squarederror")),
            tree_method=str(p.get("tree_method", "hist")),
            n_jobs=int(p.get("n_jobs", -1)),
            random_state=int(p.get("seed", 0)),
            early_stopping_rounds=early_stopping_rounds,
        )

    if t == "catboost":
        try:
            from catboost import CatBoostRegressor
        except Exception as e:
            raise RuntimeError("catboost is required for model type 'catboost'") from e

        od_wait = p.get("early_stopping_rounds", None)
        if od_wait is not None:
            od_wait = int(od_wait)

        kwargs: dict[str, Any] = {}
        if od_wait is not None:
            kwargs["od_type"] = "Iter"
            kwargs["od_wait"] = od_wait

        # CatBoost handles scaling internally; keep the interface consistent with other tabular models.
        return CatBoostRegressor(
            iterations=int(p.get("iterations", 5000)),
            learning_rate=float(p.get("learning_rate", 0.03)),
            depth=int(p.get("depth", 8)),
            l2_leaf_reg=float(p.get("l2_leaf_reg", 3.0)),
            loss_function=str(p.get("loss_function", "RMSE")),
            random_seed=int(p.get("seed", 0)),
            verbose=False,
            **kwargs,
        )

    if t == "torch_film_mlp":
        try:
            from physprop.torch_models import TorchFilmMLPRegressor, TorchMLPConfig
        except Exception as e:
            raise RuntimeError("torch is required for model type 'torch_film_mlp'") from e

        n_struct = int(p.get("n_struct", 0))
        n_cond = int(p.get("n_cond", 0))
        hidden_layer_sizes = tuple(int(x) for x in p.get("hidden_layer_sizes", [512, 256]))
        cfg = TorchMLPConfig(
            n_struct=n_struct,
            n_cond=n_cond,
            hidden_dims=hidden_layer_sizes,
            dropout=float(p.get("dropout", 0.1)),
            lr=float(p.get("lr", 1e-3)),
            weight_decay=float(p.get("weight_decay", 1e-4)),
            batch_size=int(p.get("batch_size", 256)),
            max_epochs=int(p.get("max_epochs", 500)),
            patience=int(p.get("patience", 50)),
            seed=int(p.get("seed", 0)),
            film=bool(p.get("film", True)),
            concat_conditions=bool(p.get("concat_conditions", True)),
        )
        return TorchFilmMLPRegressor(cfg)

    if t == "np_film_mlp":
        from physprop.np_models import NumpyFilmMLPRegressor, NumpyFilmMLPConfig

        n_struct = int(p.get("n_struct", 0))
        n_cond = int(p.get("n_cond", 0))
        hidden_layer_sizes = tuple(int(x) for x in p.get("hidden_layer_sizes", [512, 256]))
        cfg = NumpyFilmMLPConfig(
            n_struct=n_struct,
            n_cond=n_cond,
            hidden_dims=hidden_layer_sizes,
            dropout=float(p.get("dropout", 0.1)),
            lr=float(p.get("lr", 1e-3)),
            weight_decay=float(p.get("weight_decay", 1e-4)),
            batch_size=int(p.get("batch_size", 256)),
            max_epochs=int(p.get("max_epochs", 500)),
            patience=int(p.get("patience", 50)),
            seed=int(p.get("seed", 0)),
            film=bool(p.get("film", True)),
            concat_conditions=bool(p.get("concat_conditions", True)),
        )
        return NumpyFilmMLPRegressor(cfg)

    raise ValueError(f"Unknown model type: {t}")
