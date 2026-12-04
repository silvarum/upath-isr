"""Command-line interface for validated UPath inference and benchmarking."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

from .benchmark import run_benchmarks
from .runtime import CHECKPOINTS, UPathInference
from .validation import validate_equivalence


def _json_dump(value: object, output: Path | None = None) -> None:
    text = json.dumps(value, indent=2, ensure_ascii=False) + "\n"
    if output is None:
        sys.stdout.write(text)
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(text, encoding="utf-8")
        print(output)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="upath-inference")
    parser.add_argument("--upath-root", default=os.environ.get("UPATH_ROOT", str(Path(__file__).resolve().parents[2] / "UPath")))
    subparsers = parser.add_subparsers(dest="command", required=True)

    infer = subparsers.add_parser("infer", help="write one correction-factor map as .npy")
    infer.add_argument("--grid", type=Path, required=True, help="2-D binary .npy obstacle grid")
    infer.add_argument("--goal", nargs=2, type=int, metavar=("ROW", "COLUMN"), required=True)
    infer.add_argument("--device", default="cpu")
    infer.add_argument("--output", type=Path, required=True)
    infer.add_argument("--metadata", type=Path)

    inspect_cmd = subparsers.add_parser("inspect", help="validate a checkpoint and print metadata")
    inspect_cmd.add_argument("--size", type=int, choices=sorted(CHECKPOINTS), required=True)
    inspect_cmd.add_argument("--device", default="cpu")

    benchmark = subparsers.add_parser("benchmark", help="benchmark batch-size-1 inference")
    benchmark.add_argument("--sizes", nargs="+", type=int, choices=sorted(CHECKPOINTS), default=[64, 128])
    benchmark.add_argument("--devices", nargs="+", default=["cpu"])
    benchmark.add_argument("--warmup", type=int, default=10)
    benchmark.add_argument("--iterations", type=int, default=100)
    benchmark.add_argument("--cpu-threads", type=int, default=1)
    benchmark.add_argument("--output", type=Path)

    validate = subparsers.add_parser("validate", help="compare with the original PyTorch path")
    validate.add_argument("--sizes", nargs="+", type=int, choices=sorted(CHECKPOINTS), default=[64, 128])
    validate.add_argument("--devices", nargs="+", default=["cpu"])
    validate.add_argument("--output", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "infer":
        grid = np.load(args.grid, allow_pickle=False)
        size = grid.shape[0] if grid.ndim == 2 and grid.shape[0] == grid.shape[1] else -1
        runtime = UPathInference(size, device=args.device, upath_root=args.upath_root)
        correction_factors = runtime.predict(grid, args.goal)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.output, correction_factors, allow_pickle=False)
        metadata = {
            **runtime.metadata(),
            "input_grid": str(args.grid.resolve()),
            "goal": list(args.goal),
            "output": str(args.output.resolve()),
            "output_shape": list(correction_factors.shape),
            "output_dtype": str(correction_factors.dtype),
            "output_min": float(correction_factors.min()),
            "output_max": float(correction_factors.max()),
            "output_all_finite": bool(np.isfinite(correction_factors).all()),
        }
        _json_dump(metadata, args.metadata)
        return 0
    if args.command == "inspect":
        runtime = UPathInference(args.size, device=args.device, upath_root=args.upath_root)
        _json_dump(runtime.metadata())
        return 0
    if args.command == "benchmark":
        report = run_benchmarks(
            args.sizes,
            args.devices,
            warmup=args.warmup,
            iterations=args.iterations,
            upath_root=args.upath_root,
            cpu_threads=args.cpu_threads,
        )
        _json_dump(report, args.output)
        return 0
    if args.command == "validate":
        report = validate_equivalence(args.sizes, args.devices, args.upath_root)
        _json_dump(report, args.output)
        return 0
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
