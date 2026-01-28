from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
from rdkit import DataStructs
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors


@dataclass(frozen=True)
class MorganFpConfig:
    radius: int = 2
    n_bits: int = 2048


def _rdkit_mol_from_smiles(smiles: str) -> Chem.Mol:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    return mol


@lru_cache(maxsize=200000)
def _cached_mol(smiles: str) -> Chem.Mol:
    return _rdkit_mol_from_smiles(smiles)


@lru_cache(maxsize=200000)
def _cached_morgan_fp(smiles: str, radius: int, n_bits: int) -> tuple[float, ...]:
    mol = _cached_mol(smiles)
    bv = AllChem.GetMorganFingerprintAsBitVect(mol, radius=int(radius), nBits=int(n_bits))
    arr = np.zeros((int(n_bits),), dtype=np.float32)
    DataStructs.ConvertToNumpyArray(bv, arr)
    return tuple(float(x) for x in arr.tolist())


_DESC_NAMES = [name for name, _ in Descriptors._descList]
_DESC_CALCS = [fn for _, fn in Descriptors._descList]


@lru_cache(maxsize=200000)
def _cached_rdkit_desc(smiles: str) -> tuple[float, ...]:
    mol = _cached_mol(smiles)
    row: list[float] = []
    for fn in _DESC_CALCS:
        try:
            v = fn(mol)
        except Exception:
            v = np.nan
        if v is None or not np.isfinite(v):
            row.append(0.0)
        else:
            row.append(float(v))
    return tuple(row)


def featurize_morgan_fp(smiles: list[str], config: MorganFpConfig) -> np.ndarray:
    rows = [_cached_morgan_fp(s, int(config.radius), int(config.n_bits)) for s in smiles]
    return np.asarray(rows, dtype=np.float32)


def featurize_rdkit_descriptors(smiles: list[str]) -> tuple[np.ndarray, list[str]]:
    rows = [_cached_rdkit_desc(s) for s in smiles]
    x = np.asarray(rows, dtype=np.float32)
    return x, list(_DESC_NAMES)


def featurize(
    df: pd.DataFrame,
    *,
    feature_type: str,
    morgan: MorganFpConfig,
    include_conditions: bool = True,
    condition_features: str = "basic",
    interaction_features: str = "none",
) -> tuple[np.ndarray, dict[str, object]]:
    smiles = df["smiles_canon"].astype(str).tolist()

    meta: dict[str, object] = {"feature_type": feature_type, "include_conditions": include_conditions}
    if feature_type == "morgan_fp":
        x_struct = featurize_morgan_fp(smiles, morgan)
        meta["morgan"] = {"radius": morgan.radius, "n_bits": morgan.n_bits}
        meta["feature_names"] = [f"fp_{i}" for i in range(x_struct.shape[1])]
    elif feature_type == "rdkit_desc":
        x_struct, names = featurize_rdkit_descriptors(smiles)
        meta["feature_names"] = names
    elif feature_type in {"desc_fp", "rdkit_desc+morgan_fp"}:
        x_desc, names = featurize_rdkit_descriptors(smiles)
        x_fp = featurize_morgan_fp(smiles, morgan)
        x_struct = np.concatenate([x_desc, x_fp], axis=1).astype(np.float32)
        meta["morgan"] = {"radius": morgan.radius, "n_bits": morgan.n_bits}
        meta["feature_names"] = list(names) + [f"fp_{i}" for i in range(x_fp.shape[1])]
    else:
        raise ValueError(f"Unknown feature_type: {feature_type}")

    if include_conditions:
        t = df["T"].to_numpy(dtype=np.float32)
        if condition_features == "basic":
            p = df["P"].to_numpy(dtype=np.float32)
            x_cond = np.stack([t, p], axis=1)
            cond_names = ["T", "P"]
        elif condition_features == "physics":
            p = df["P"].to_numpy(dtype=np.float32)
            # Simple physics-inspired transforms commonly used in thermo correlations:
            # log(T), 1/T, log(P) to help extrapolation and wide-range scaling.
            t_safe = np.maximum(t, 1e-12)
            p_safe = np.maximum(p, 1e-12)
            x_cond = np.stack([t, p, np.log(t_safe), 1.0 / t_safe, np.log(p_safe)], axis=1)
            cond_names = ["T", "P", "logT", "invT", "logP"]
        elif condition_features in {"t_only", "temperature_only"}:
            x_cond = t.reshape(-1, 1)
            cond_names = ["T"]
        elif condition_features in {"t_physics", "temperature_physics"}:
            t_safe = np.maximum(t, 1e-12)
            x_cond = np.stack([t, np.log(t_safe), 1.0 / t_safe], axis=1)
            cond_names = ["T", "logT", "invT"]
        else:
            raise ValueError(f"Unknown condition_features: {condition_features}")

        interaction_features = str(interaction_features).strip().lower()
        if interaction_features == "none":
            x = np.concatenate([x_struct, x_cond], axis=1)
            n_interact = 0
        elif interaction_features == "struct_x_cond":
            # Structure-conditioned linear terms: concatenate x_struct * each condition feature.
            # This enables extrapolation in T/P while allowing structure-dependent slopes.
            x_interact = np.concatenate([x_struct * x_cond[:, [j]] for j in range(x_cond.shape[1])], axis=1)
            x = np.concatenate([x_struct, x_cond, x_interact], axis=1)
            n_interact = int(x_interact.shape[1])
        else:
            raise ValueError(f"Unknown interaction_features: {interaction_features}")
        meta["n_struct"] = int(x_struct.shape[1])
        meta["n_cond"] = int(x_cond.shape[1])
        meta["n_interact"] = int(n_interact)
        meta["condition_features"] = condition_features
        meta["interaction_features"] = interaction_features
        meta["condition_feature_names"] = cond_names
    else:
        x = x_struct
        meta["n_struct"] = int(x_struct.shape[1])
        meta["n_cond"] = 0
        meta["n_interact"] = 0

    return x.astype(np.float32), meta
