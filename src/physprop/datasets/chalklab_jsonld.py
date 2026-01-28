from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from rdkit import Chem


@dataclass(frozen=True)
class ChalklabParseConfig:
    quantitykind: str
    require_pure_substance: bool = True
    require_temperature: bool = True
    require_pressure: bool = False
    phase: str | None = None
    max_files: int | None = None


_PRESSURE_UNIT_SCALE_TO_PA: dict[str, float] = {
    "qudt:PA": 1.0,
    "qudt:KiloPA": 1e3,
    "qudt:MegaPA": 1e6,
    "qudt:BAR": 1e5,
    "qudt:ATM": 101325.0,
}

_TEMP_UNIT_TO_K: dict[str, tuple[float, float]] = {
    "qudt:K": (1.0, 0.0),
    "qudt:DEG_C": (1.0, 273.15),
}

_DENSITY_UNIT_TO_KG_M3: dict[str, float] = {
    "qudt:KiloGM-PER-M3": 1.0,
    "qudt:GM-PER-CentiM3": 1000.0,
    "qudt:GM-PER-ML": 1000.0,
}

_VISCOSITY_UNIT_TO_PA_S: dict[str, float] = {
    "qudt:PA-SEC": 1.0,
    "qudt:MilliPA-SEC": 1e-3,
    "qudt:MicroPA-SEC": 1e-6,
}


def _inchi_to_canonical_smiles(inchi: str) -> str | None:
    mol = Chem.MolFromInchi(inchi)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)


def _safe_get(d: dict[str, Any], key: str, default: Any = None) -> Any:
    return d.get(key, default) if isinstance(d, dict) else default


def _iter_jsonld_files(root: Path) -> Iterable[Path]:
    yield from root.rglob("*.jsonld")


def _index_facets_by_id(facets: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for f in facets:
        fid = f.get("@id")
        if isinstance(fid, str):
            out[fid] = f
    return out


def _is_pure_substance(facets: list[dict[str, Any]]) -> bool:
    chemicals = [f for f in facets if f.get("@type") == "sdo:chemical"]
    for c in chemicals:
        if str(c.get("composition", "")).strip().lower() == "pure substance":
            return True
    return False


def _extract_primary_substance(facets: list[dict[str, Any]]) -> dict[str, Any] | None:
    substances = [f for f in facets if f.get("@type") == "sdo:substance"]
    if len(substances) != 1:
        return None
    return substances[0]


def _find_condition_value(
    condition_ids: list[str],
    *,
    facets_by_id: dict[str, dict[str, Any]],
    quantity_kind: str,
    datum_phase: str | None,
) -> tuple[float | None, str | None]:
    for cid in condition_ids:
        cond = facets_by_id.get(cid)
        if cond is None:
            continue
        qid = cond.get("quantity#")
        if not isinstance(qid, str):
            continue
        q = facets_by_id.get(qid)
        if q is None:
            continue

        qk = str(q.get("quantitykind", "")).strip()
        if qk != quantity_kind:
            continue

        q_phase = q.get("phase")
        if datum_phase is not None and isinstance(q_phase, str) and q_phase and q_phase != datum_phase:
            continue

        val = cond.get("number")
        if isinstance(val, (int, float)):
            return float(val), str(q.get("unit#", "")) or None

    return None, None


def _convert_temperature_to_K(value: float, unit_code: str | None) -> float | None:
    if unit_code is None:
        return None
    if unit_code not in _TEMP_UNIT_TO_K:
        return None
    scale, offset = _TEMP_UNIT_TO_K[unit_code]
    return value * scale + offset


def _convert_pressure_to_Pa(value: float, unit_code: str | None) -> float | None:
    if unit_code is None:
        return None
    scale = _PRESSURE_UNIT_SCALE_TO_PA.get(unit_code)
    if scale is None:
        return None
    return value * scale


def _convert_mass_density_to_kg_m3(value: float, unit_code: str | None) -> float | None:
    if unit_code is None:
        return None
    scale = _DENSITY_UNIT_TO_KG_M3.get(unit_code)
    if scale is None:
        return None
    return value * scale


def _convert_dynamic_viscosity_to_Pa_s(value: float, unit_code: str | None) -> float | None:
    if unit_code is None:
        return None
    scale = _VISCOSITY_UNIT_TO_PA_S.get(unit_code)
    if scale is None:
        return None
    return value * scale


def build_table_from_chalklab_jsonld(root: Path, config: ChalklabParseConfig) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    files = list(_iter_jsonld_files(root))
    if config.max_files is not None:
        files = files[: config.max_files]

    for path in files:
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
            graph = doc.get("@graph", {})
            scidata = graph.get("scidata", {})
            system = scidata.get("system", {})
            dataset = scidata.get("dataset", {})
            facets = system.get("facets", [])
            if not isinstance(facets, list):
                continue

            if config.require_pure_substance and not _is_pure_substance(facets):
                continue

            substance = _extract_primary_substance(facets)
            if substance is None:
                continue

            inchi = substance.get("inchi")
            if not isinstance(inchi, str) or not inchi.startswith("InChI="):
                continue
            smiles = _inchi_to_canonical_smiles(inchi)
            if smiles is None:
                continue

            facets_by_id = _index_facets_by_id(facets)

            datapoints = dataset.get("datapoint", [])
            if not isinstance(datapoints, list):
                continue

            for dp in datapoints:
                if not isinstance(dp, dict):
                    continue
                condition_ids = dp.get("conditions", [])
                if not isinstance(condition_ids, list):
                    condition_ids = []
                condition_ids = [c for c in condition_ids if isinstance(c, str)]

                data_list = dp.get("data", [])
                if not isinstance(data_list, list):
                    data_list = []

                for datum in data_list:
                    if not isinstance(datum, dict):
                        continue
                    if str(datum.get("quantitykind", "")).strip() != config.quantitykind:
                        continue
                    if config.phase is not None and str(datum.get("phase", "")).strip() != config.phase:
                        continue

                    y_raw = datum.get("number")
                    if not isinstance(y_raw, (int, float)):
                        continue
                    y_raw = float(y_raw)
                    y_unit_code = datum.get("unit#")
                    y_unit_code = str(y_unit_code) if isinstance(y_unit_code, str) else None
                    y_error = datum.get("error")
                    y_error = float(y_error) if isinstance(y_error, (int, float)) else np.nan
                    y_errortype = datum.get("errortype")
                    y_errortype = str(y_errortype) if isinstance(y_errortype, str) else None

                    datum_phase = str(datum.get("phase")) if isinstance(datum.get("phase"), str) else None
                    t_raw, t_unit = _find_condition_value(
                        condition_ids, facets_by_id=facets_by_id, quantity_kind="Temperature", datum_phase=datum_phase
                    )
                    p_raw, p_unit = _find_condition_value(
                        condition_ids, facets_by_id=facets_by_id, quantity_kind="Pressure", datum_phase=datum_phase
                    )

                    if config.require_temperature and t_raw is None:
                        continue
                    if config.require_pressure and p_raw is None:
                        continue

                    tK = _convert_temperature_to_K(t_raw, t_unit) if t_raw is not None else None
                    pPa = _convert_pressure_to_Pa(p_raw, p_unit) if p_raw is not None else None

                    if config.require_temperature and tK is None:
                        continue
                    if config.require_pressure and p_raw is not None and pPa is None:
                        continue

                    # Only implement a few key target conversions. For other properties, keep raw + unit fields.
                    y = y_raw
                    if config.quantitykind == "Mass density":
                        y_conv = _convert_mass_density_to_kg_m3(y_raw, y_unit_code)
                        if y_conv is None:
                            continue
                        y = y_conv
                    elif config.quantitykind == "Dynamic viscosity":
                        y_conv = _convert_dynamic_viscosity_to_Pa_s(y_raw, y_unit_code)
                        if y_conv is None:
                            continue
                        y = y_conv

                    doi = None
                    sources = graph.get("sources", [])
                    if isinstance(sources, list):
                        for s in sources:
                            if not isinstance(s, dict):
                                continue
                            url = s.get("url")
                            if not isinstance(url, str):
                                continue
                            if url.startswith("https://doi.org/"):
                                doi = url.removeprefix("https://doi.org/").strip()
                                break
                            if url.startswith("http://doi.org/"):
                                doi = url.removeprefix("http://doi.org/").strip()
                                break

                    rows.append(
                        {
                            "source_file": str(path),
                            "doi": doi,
                            "quantitykind": config.quantitykind,
                            "quantity": datum.get("quantity"),
                            "phase": datum.get("phase"),
                            "unit_code": y_unit_code,
                            "y": float(y),
                            "y_error": y_error,
                            "y_errortype": y_errortype,
                            "T": float(tK) if tK is not None else np.nan,
                            "P": float(pPa) if pPa is not None else np.nan,
                            "inchi": inchi,
                            "smiles": smiles,
                            "inchikey": substance.get("inchikey"),
                            "name": substance.get("name"),
                        }
                    )
        except Exception:
            continue

    df = pd.DataFrame(rows)
    if len(df) == 0:
        return df

    df["T"] = pd.to_numeric(df["T"], errors="coerce")
    df["P"] = pd.to_numeric(df["P"], errors="coerce")
    df["y"] = pd.to_numeric(df["y"], errors="coerce")
    if "y_error" in df.columns:
        df["y_error"] = pd.to_numeric(df["y_error"], errors="coerce")
    df = df.dropna(subset=["T", "y", "smiles"]).reset_index(drop=True)
    return df
