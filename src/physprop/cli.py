from __future__ import annotations

import argparse
from pathlib import Path

from physprop.experiment import run_experiment
from physprop.datasets.build import build_chalklab_dataset
from physprop.datasets.chalklab_jsonld import ChalklabParseConfig
from physprop.sweep import run_sweep


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="physprop", description="Physprop baselines runner.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="Run one experiment from YAML config.")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--override_out_dir", type=Path, default=None)

    sweep = sub.add_parser("sweep", help="Run a sweep (splits/models/seeds) from YAML config.")
    sweep.add_argument("--config", type=Path, required=True)

    build = sub.add_parser("build-dataset", help="Build a tabular dataset from chalklab ThermoML JSON-LD bundles.")
    build.add_argument("--input_root", type=Path, required=True)
    build.add_argument("--out", type=Path, required=True)
    build.add_argument("--quantitykind", type=str, required=True, help='e.g. "Mass density"')
    build.add_argument("--phase", type=str, default=None, help='e.g. "liquid" or "gas"; omit for any')
    build.add_argument("--require_pressure", action="store_true")
    build.add_argument("--max_files", type=int, default=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.cmd == "run":
        run_experiment(config_path=args.config, override_out_dir=args.override_out_dir)
        return 0
    if args.cmd == "sweep":
        run_sweep(config_path=args.config)
        return 0
    if args.cmd == "build-dataset":
        cfg = ChalklabParseConfig(
            quantitykind=args.quantitykind,
            require_pressure=bool(args.require_pressure),
            phase=args.phase,
            max_files=args.max_files,
        )
        build_chalklab_dataset(input_root=args.input_root, out_path=args.out, config=cfg)
        return 0

    raise RuntimeError(f"Unknown command: {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
