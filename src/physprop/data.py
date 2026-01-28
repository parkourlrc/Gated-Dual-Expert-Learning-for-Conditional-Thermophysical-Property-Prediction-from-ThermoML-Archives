from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem


@dataclass(frozen=True)
class DatasetColumns:
    smiles: str = "smiles"
    inchi: str = "inchi"
    temperature: str = "T"
    pressure: str = "P"
    target: str = "y"
    target_error: str = "y_error"
    property: str = "property"


def _to_canonical_smiles(smiles: str | None) -> str | None:
    if smiles is None:
        return None
    smiles = str(smiles).strip()
    if not smiles:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)


def _inchi_to_smiles(inchi: str | None) -> str | None:
    if inchi is None:
        return None
    inchi = str(inchi).strip()
    if not inchi:
        return None
    mol = Chem.MolFromInchi(inchi)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)


def load_table_dataset(
    path: Path,
    columns: DatasetColumns,
    *,
    property_name: str | None = None,
) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8")

    if property_name is not None and columns.property in df.columns:
        df = df[df[columns.property].astype(str) == property_name].copy()

    if columns.smiles not in df.columns and columns.inchi not in df.columns:
        raise ValueError(f"Need `{columns.smiles}` or `{columns.inchi}` column in {path}")

    if columns.temperature not in df.columns or columns.pressure not in df.columns:
        raise ValueError(f"Need `{columns.temperature}` and `{columns.pressure}` columns in {path}")

    if columns.target not in df.columns:
        raise ValueError(f"Need `{columns.target}` column in {path}")

    smiles_raw = df[columns.smiles] if columns.smiles in df.columns else None
    inchi_raw = df[columns.inchi] if columns.inchi in df.columns else None

    smiles_canon: list[str | None] = []
    for i in range(len(df)):
        s = None if smiles_raw is None else smiles_raw.iloc[i]
        s = _to_canonical_smiles(s)
        if s is None and inchi_raw is not None:
            s = _inchi_to_smiles(inchi_raw.iloc[i])
        smiles_canon.append(s)

    df = df.copy()
    df["smiles_canon"] = smiles_canon
    df = df[df["smiles_canon"].notna()].copy()

    df["T"] = pd.to_numeric(df[columns.temperature], errors="coerce")
    df["P"] = pd.to_numeric(df[columns.pressure], errors="coerce")
    df["y"] = pd.to_numeric(df[columns.target], errors="coerce")
    if columns.target_error in df.columns:
        df["y_error"] = pd.to_numeric(df[columns.target_error], errors="coerce")
    # Pressure can be missing in some archives; keep it for optional downstream imputation.
    df = df.dropna(subset=["T", "y"]).copy()

    df["T"] = df["T"].astype(float)
    df["P"] = df["P"].astype(float)
    df["y"] = df["y"].astype(float)
    if "y_error" in df.columns:
        df["y_error"] = df["y_error"].astype(float)

    df = df.reset_index(drop=True)
    keep = ["smiles_canon", "T", "P", "y"]
    if "y_error" in df.columns:
        keep.append("y_error")
    if columns.property in df.columns:
        keep.append(columns.property)
    return df[keep]


def add_temperature_pressure_features(df: pd.DataFrame) -> np.ndarray:
    return df[["T", "P"]].to_numpy(dtype=float)
