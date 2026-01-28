from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


def _safe_get(d: dict[str, Any], *keys: str) -> Any:
    cur: Any = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    return cur


def _augment_from_metrics(df: pd.DataFrame) -> pd.DataFrame:
    if "out_dir" not in df.columns:
        return df

    out_dirs = [Path(p) for p in df["out_dir"].dropna().unique().tolist()]
    meta_by_out_dir: dict[str, dict[str, Any]] = {}

    for out_dir in out_dirs:
        metrics_path = out_dir / "metrics.json"
        if not metrics_path.exists():
            continue
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception:
            continue

        featurize = metrics.get("featurize", {}) if isinstance(metrics, dict) else {}
        model = metrics.get("model", {}) if isinstance(metrics, dict) else {}
        weights = metrics.get("weights", {}) if isinstance(metrics, dict) else {}

        ood_feat = _safe_get(model, "ood", "featurize") or {}
        in_feat = _safe_get(model, "in_range", "featurize") or {}

        meta_by_out_dir[str(out_dir)] = {
            "feature_type": featurize.get("feature_type"),
            "include_conditions": featurize.get("include_conditions"),
            "condition_features": featurize.get("condition_features"),
            "interaction_features": featurize.get("interaction_features"),
            "model": model.get("type"),
            "weights_type": weights.get("type"),
            "ood_feature_type": ood_feat.get("feature_type"),
            "ood_include_conditions": ood_feat.get("include_conditions"),
            "ood_condition_features": ood_feat.get("condition_features"),
            "ood_interaction_features": ood_feat.get("interaction_features"),
            "in_range_feature_type": in_feat.get("feature_type"),
            "in_range_include_conditions": in_feat.get("include_conditions"),
            "in_range_condition_features": in_feat.get("condition_features"),
            "in_range_interaction_features": in_feat.get("interaction_features"),
        }

    if not meta_by_out_dir:
        return df

    meta_df = pd.DataFrame.from_dict(meta_by_out_dir, orient="index")
    meta_df.index.name = "out_dir"
    meta_df = meta_df.reset_index()

    merged = df.merge(meta_df, on="out_dir", how="left", suffixes=("", "_m"))
    for col in [
        "feature_type",
        "include_conditions",
        "condition_features",
        "interaction_features",
        "model",
        "weights_type",
        "ood_feature_type",
        "ood_include_conditions",
        "ood_condition_features",
        "ood_interaction_features",
    ]:
        mcol = f"{col}_m"
        if mcol in merged.columns:
            merged[col] = merged[mcol].where(~merged[mcol].isna(), merged.get(col))
            merged = merged.drop(columns=[mcol])

    # Keep extra effective columns if they exist; they can help debug/report hybrids.
    return merged


def summarize(summary_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(summary_csv, encoding="utf-8")
    df = _augment_from_metrics(df)
    group_cols = ["split", "feature_type", "include_conditions", "model"]
    for optional in [
        "variant",
        "condition_features",
        "interaction_features",
        "ood_feature_type",
        "ood_include_conditions",
        "ood_condition_features",
        "ood_interaction_features",
        "weights_type",
    ]:
        if optional in df.columns:
            group_cols.append(optional)
    agg = (
        df.groupby(group_cols, dropna=False)
        .agg(
            n_runs=("tag", "count"),
            test_rmse_mean=("test_rmse", "mean"),
            test_rmse_std=("test_rmse", "std"),
            test_mae_mean=("test_mae", "mean"),
            test_mae_std=("test_mae", "std"),
            val_rmse_mean=("val_rmse", "mean"),
            val_rmse_std=("val_rmse", "std"),
        )
        .reset_index()
        .sort_values(["split", "test_rmse_mean", "test_mae_mean"], ascending=[True, True, True])
    )
    return agg


def to_markdown_table(df: pd.DataFrame) -> str:
    show = df.copy()
    def fmt(m, s):
        if pd.isna(s):
            return f"{m:.4g}"
        return f"{m:.4g} ± {s:.2g}"

    show["test_rmse"] = [fmt(m, s) for m, s in zip(show["test_rmse_mean"], show["test_rmse_std"])]
    show["test_mae"] = [fmt(m, s) for m, s in zip(show["test_mae_mean"], show["test_mae_std"])]
    show["val_rmse"] = [fmt(m, s) for m, s in zip(show["val_rmse_mean"], show["val_rmse_std"])]
    show = show.drop(columns=[c for c in show.columns if c.endswith("_mean") or c.endswith("_std")])
    cols = list(show.columns)
    lines = []
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("| " + " | ".join(["---"] * len(cols)) + " |")
    for _, row in show.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            s = "" if pd.isna(v) else str(v)
            vals.append(s.replace("|", "\\|"))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary_csv", type=Path, required=True)
    ap.add_argument("--out_md", type=Path, required=True)
    args = ap.parse_args()

    df = summarize(args.summary_csv)
    best = df.sort_values(["split", "test_rmse_mean", "test_mae_mean"], ascending=[True, True, True]).groupby("split").head(1)
    md = "# Sweep Summary\n\n"
    md += "## Best (by split, lowest test RMSE)\n\n"
    md += to_markdown_table(best) + "\n\n"
    md += "## Full table (mean ± std over seeds)\n\n"
    md += to_markdown_table(df) + "\n"
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(md, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
