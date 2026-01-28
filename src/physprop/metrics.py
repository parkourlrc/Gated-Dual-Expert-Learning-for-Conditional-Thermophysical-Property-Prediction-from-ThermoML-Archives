from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RegressionMetrics:
    mae: float
    rmse: float
    r2: float
    n: int


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> RegressionMetrics:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    denom = float(np.sum((y_true - float(np.mean(y_true))) ** 2))
    r2 = float(1.0 - (float(np.sum(err**2)) / denom)) if denom > 0 else float("nan")
    return RegressionMetrics(mae=mae, rmse=rmse, r2=r2, n=int(len(y_true)))


def bin_series(values: pd.Series, *, bins: int) -> pd.Series:
    return pd.cut(values, bins=bins, include_lowest=True)


def grouped_metrics(
    df: pd.DataFrame,
    *,
    y_col: str = "y",
    yhat_col: str = "yhat",
    group_cols: list[str],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for key, g in df.groupby(group_cols, dropna=False):
        m = regression_metrics(g[y_col].to_numpy(), g[yhat_col].to_numpy())
        if not isinstance(key, tuple):
            key = (key,)
        row: dict[str, object] = {"n": m.n, "mae": m.mae, "rmse": m.rmse, "r2": m.r2}
        for col, v in zip(group_cols, key, strict=True):
            row[col] = str(v)
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["rmse", "mae"], ascending=True).reset_index(drop=True)

