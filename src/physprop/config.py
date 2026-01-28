from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def deep_get(d: dict[str, Any], keys: list[str], default: Any = None) -> Any:
    current: Any = d
    for key in keys:
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


@dataclass(frozen=True)
class RunConfig:
    seed: int
    out_dir: Path


def parse_run_config(raw: dict[str, Any]) -> RunConfig:
    seed = int(deep_get(raw, ["run", "seed"], 7))
    out_dir = Path(deep_get(raw, ["run", "out_dir"], "runs/run"))
    return RunConfig(seed=seed, out_dir=out_dir)

