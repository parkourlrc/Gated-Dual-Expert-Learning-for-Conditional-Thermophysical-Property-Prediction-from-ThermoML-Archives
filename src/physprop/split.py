from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.model_selection import GroupShuffleSplit, ShuffleSplit


@dataclass(frozen=True)
class SplitIndices:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def _sizes(train_size: float, val_size: float, test_size: float) -> tuple[float, float, float]:
    total = train_size + val_size + test_size
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"train/val/test must sum to 1.0, got {total}")
    return train_size, val_size, test_size


def split_random(
    n: int,
    *,
    seed: int,
    train_size: float,
    val_size: float,
    test_size: float,
) -> SplitIndices:
    _sizes(train_size, val_size, test_size)
    idx = np.arange(n)
    ss1 = ShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    trainval_idx, test_idx = next(ss1.split(idx))
    ss2 = ShuffleSplit(n_splits=1, test_size=val_size / (train_size + val_size), random_state=seed)
    train_idx, val_idx = next(ss2.split(trainval_idx))
    return SplitIndices(train=trainval_idx[train_idx], val=trainval_idx[val_idx], test=test_idx)


def split_group(
    groups: np.ndarray,
    *,
    seed: int,
    train_size: float,
    val_size: float,
    test_size: float,
) -> SplitIndices:
    _sizes(train_size, val_size, test_size)
    n = len(groups)
    idx = np.arange(n)

    gss1 = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    trainval_idx, test_idx = next(gss1.split(idx, groups=groups))

    groups_trainval = groups[trainval_idx]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=val_size / (train_size + val_size), random_state=seed)
    train_rel, val_rel = next(gss2.split(trainval_idx, groups=groups_trainval))
    train_idx = trainval_idx[train_rel]
    val_idx = trainval_idx[val_rel]
    return SplitIndices(train=train_idx, val=val_idx, test=test_idx)


def split_molecule(df: pd.DataFrame, *, seed: int, train_size: float, val_size: float, test_size: float) -> SplitIndices:
    groups = df["smiles_canon"].astype(str).to_numpy()
    return split_group(groups, seed=seed, train_size=train_size, val_size=val_size, test_size=test_size)


def _murcko_scaffold(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    if scaffold is None:
        return smiles
    scaf_smiles = Chem.MolToSmiles(scaffold, canonical=True)
    # For acyclic molecules, Bemis–Murcko scaffold can be empty; fall back to molecule-level grouping.
    return scaf_smiles if scaf_smiles else smiles


def split_scaffold(df: pd.DataFrame, *, seed: int, train_size: float, val_size: float, test_size: float) -> SplitIndices:
    groups = df["smiles_canon"].astype(str).map(_murcko_scaffold).to_numpy()
    return split_group(groups, seed=seed, train_size=train_size, val_size=val_size, test_size=test_size)


def split_condition_ood(
    df: pd.DataFrame,
    *,
    seed: int,
    train_size: float,
    val_size: float,
    test_size: float,
    quantile: float,
) -> SplitIndices:
    _sizes(train_size, val_size, test_size)
    if not (0.0 < quantile < 1.0):
        raise ValueError("quantile must be in (0,1)")

    t = df["T"].to_numpy(dtype=float)
    cutoff = float(np.quantile(t, quantile))
    # Guard against degenerate quantiles that pick the max -> empty test set.
    if not np.any(t > cutoff):
        unique = np.unique(t)
        if len(unique) >= 2:
            cutoff = float(unique[-2])

    test_mask = t > cutoff
    test_idx = np.where(test_mask)[0]
    trainval_idx = np.where(~test_mask)[0]

    if len(test_idx) == 0 or len(trainval_idx) < 3:
        raise ValueError("Condition OOD split produced empty test or too-small train set; adjust quantile or data.")

    # split train/val within trainval
    ss = ShuffleSplit(n_splits=1, test_size=val_size / (train_size + val_size), random_state=seed)
    train_rel, val_rel = next(ss.split(trainval_idx))
    train_idx = trainval_idx[train_rel]
    val_idx = trainval_idx[val_rel]
    return SplitIndices(train=train_idx, val=val_idx, test=test_idx)


def make_split(
    df: pd.DataFrame,
    *,
    split_type: str,
    seed: int,
    train_size: float,
    val_size: float,
    test_size: float,
    condition_ood_quantile: float = 0.8,
) -> SplitIndices:
    if split_type == "random":
        return split_random(len(df), seed=seed, train_size=train_size, val_size=val_size, test_size=test_size)
    if split_type == "molecule":
        return split_molecule(df, seed=seed, train_size=train_size, val_size=val_size, test_size=test_size)
    if split_type == "scaffold":
        return split_scaffold(df, seed=seed, train_size=train_size, val_size=val_size, test_size=test_size)
    if split_type == "condition_ood":
        return split_condition_ood(
            df,
            seed=seed,
            train_size=train_size,
            val_size=val_size,
            test_size=test_size,
            quantile=condition_ood_quantile,
        )
    raise ValueError(f"Unknown split type: {split_type}")
