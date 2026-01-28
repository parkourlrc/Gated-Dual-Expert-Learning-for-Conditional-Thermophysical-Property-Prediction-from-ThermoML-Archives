from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--out_json", type=Path, required=True)
    ap.add_argument("--out_md", type=Path, required=True)
    args = ap.parse_args()

    df = pd.read_csv(args.csv, encoding="utf-8")
    stats = {
        "n_rows": int(len(df)),
        "n_molecules": int(df["smiles"].nunique()) if "smiles" in df.columns else None,
        "n_doi": int(df["doi"].nunique()) if "doi" in df.columns else None,
        "T_min": float(df["T"].min()) if "T" in df.columns else None,
        "T_max": float(df["T"].max()) if "T" in df.columns else None,
        "P_min": float(df["P"].min()) if "P" in df.columns else None,
        "P_max": float(df["P"].max()) if "P" in df.columns else None,
        "y_min": float(df["y"].min()) if "y" in df.columns else None,
        "y_max": float(df["y"].max()) if "y" in df.columns else None,
        "pressure_missing_frac": float(df["P"].isna().mean()) if "P" in df.columns else None,
        "columns": list(df.columns),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    md_lines = [
        "# Dataset Stats",
        "",
        f"- n_rows: `{stats['n_rows']}`",
        f"- n_molecules: `{stats['n_molecules']}`",
        f"- n_doi: `{stats['n_doi']}`",
        f"- T range (K): `{stats['T_min']:.3f}` – `{stats['T_max']:.3f}`",
        f"- P range (Pa): `{stats['P_min']:.3g}` – `{stats['P_max']:.3g}`",
        f"- y range (kg/m³): `{stats['y_min']:.3g}` – `{stats['y_max']:.3g}`",
        f"- missing P fraction: `{stats['pressure_missing_frac']:.3%}`",
        "",
        "Columns:",
        "",
        "- " + "\n- ".join([f"`{c}`" for c in stats["columns"]]),
        "",
    ]
    args.out_md.write_text("\n".join(md_lines), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

