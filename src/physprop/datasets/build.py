from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from physprop.datasets.chalklab_jsonld import ChalklabParseConfig, build_table_from_chalklab_jsonld


@dataclass(frozen=True)
class BuiltDataset:
    out_path: Path
    meta_path: Path
    n_rows: int


def build_chalklab_dataset(
    *,
    input_root: Path,
    out_path: Path,
    config: ChalklabParseConfig,
    meta: dict[str, Any] | None = None,
) -> BuiltDataset:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = build_table_from_chalklab_jsonld(input_root, config)

    if out_path.suffix.lower() == ".parquet":
        df.to_parquet(out_path, index=False)
    else:
        df.to_csv(out_path, index=False, encoding="utf-8")

    meta_path = out_path.with_suffix(out_path.suffix + ".meta.json")
    payload: dict[str, Any] = {
        "input_root": str(input_root),
        "out_path": str(out_path),
        "n_rows": int(len(df)),
        "parse_config": asdict(config),
    }
    if meta:
        payload["meta"] = meta
    meta_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    return BuiltDataset(out_path=out_path, meta_path=meta_path, n_rows=int(len(df)))

