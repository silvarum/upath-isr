#!/usr/bin/env python3
"""Generate and verify deterministic Python UPathAStar golden cases."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT.parent) not in sys.path:
    sys.path.insert(0, str(ROOT.parent))

from ros_experiment.navigation import Costmap2D, CostmapPolicy, UPathAStar, validate_path


SCHEMA_VERSION = 1
DEFAULT_GOLDEN = ROOT / "artifacts/golden/upath_astar_python_v1"
SOURCE_BENCHMARK = ROOT / "artifacts/benchmark/pure-astar-n10-20260929"
SCENARIOS = ("open", "narrow", "topology")
COST_ABS_TOLERANCE = 1e-9
COST_REL_TOLERANCE = 1e-12
EXACT_FIELDS = ("found", "reason", "path_cells", "expansions", "heuristic_mode")


def canonical_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def costmap_payload(
    data: list[int] | np.ndarray,
    width: int,
    height: int,
    resolution: float,
    origin_x: float = 0.0,
    origin_y: float = 0.0,
) -> dict[str, Any]:
    flat = np.asarray(data, dtype=np.uint8).reshape(height, width)
    return {
        "width": width,
        "height": height,
        "resolution": resolution,
        "origin_x": origin_x,
        "origin_y": origin_y,
        "data": flat.reshape(-1).tolist(),
    }


def case_definition(
    case_id: str,
    description: str,
    costmap: dict[str, Any],
    start: tuple[int, int],
    goal: tuple[int, int],
    policy: CostmapPolicy | None = None,
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "case_id": case_id,
        "description": description,
        "input": {
            "costmap": costmap,
            "policy": dataclasses.asdict(policy or CostmapPolicy()),
            "start": list(start),
            "goal": list(goal),
            "planner": {
                "correction_factor_provider": None,
                "model_size": None,
                "max_heuristic_multiplier": 4.0,
                "enable_fallback": True,
            },
        },
        "provenance": provenance or {"kind": "synthetic"},
    }


def load_benchmark_cases() -> list[dict[str, Any]]:
    cases = []
    for scenario in SCENARIOS:
        snapshots = sorted(SOURCE_BENCHMARK.glob(f"*/{scenario}/costmap.json"))
        specs = sorted(SOURCE_BENCHMARK.glob(f"*/{scenario}/scenario.json"))
        if len(snapshots) != 1 or len(specs) != 1:
            raise RuntimeError(
                f"expected one preserved costmap/scenario for {scenario}, got "
                f"{len(snapshots)}/{len(specs)}"
            )
        snapshot_path, scenario_path = snapshots[0], specs[0]
        snapshot = json.loads(snapshot_path.read_text())
        spec = json.loads(scenario_path.read_text())
        origin_x, origin_y = snapshot["origin"]
        payload = costmap_payload(
            snapshot["data"], snapshot["width"], snapshot["height"],
            snapshot["resolution"], origin_x, origin_y,
        )
        costmap = make_costmap(payload)
        start = costmap.world_to_map(*spec["start"][:2])
        goal = costmap.world_to_map(*spec["goal"][:2])
        if start is None or goal is None:
            raise RuntimeError(f"{scenario}: preserved start/goal is outside its costmap")
        cases.append(case_definition(
            f"benchmark_{scenario}",
            f"Preserved {scenario} benchmark costmap; nominal PureAStar request.",
            payload,
            start,
            goal,
            provenance={
                "kind": "preserved_benchmark",
                "source_costmap": str(snapshot_path.relative_to(ROOT)),
                "source_costmap_sha256": sha256_file(snapshot_path),
                "source_scenario": str(scenario_path.relative_to(ROOT)),
                "source_scenario_sha256": sha256_file(scenario_path),
                "seed": spec["seed"],
                "start_world": spec["start"],
                "goal_world": spec["goal"],
            },
        ))
    return cases


def synthetic_cases() -> list[dict[str, Any]]:
    lethal = 254
    unknown = 255
    cases: list[dict[str, Any]] = []

    cells = np.zeros((5, 7), dtype=np.uint8)
    cells[2, 1] = lethal
    cases.append(case_definition(
        "occupied_start", "Start cell is lethal.",
        costmap_payload(cells, 7, 5, 0.1), (1, 2), (5, 2),
    ))

    cells = np.zeros((5, 7), dtype=np.uint8)
    cells[2, 5] = lethal
    cases.append(case_definition(
        "occupied_goal", "Goal cell is lethal.",
        costmap_payload(cells, 7, 5, 0.1), (1, 2), (5, 2),
    ))

    cells = np.zeros((7, 9), dtype=np.uint8)
    cells[:, 4] = lethal
    cases.append(case_definition(
        "no_path", "A solid lethal wall separates start and goal.",
        costmap_payload(cells, 9, 7, 0.2), (1, 3), (7, 3),
    ))

    cells = np.array([[0, lethal], [lethal, 0]], dtype=np.uint8)
    cases.append(case_definition(
        "diagonal_corner_cutting", "Only a forbidden diagonal connection exists.",
        costmap_payload(cells, 2, 2, 0.1), (0, 0), (1, 1),
    ))

    cells = np.zeros((5, 9), dtype=np.uint8)
    cells[:, 4] = unknown
    cases.append(case_definition(
        "unknown_blocked", "Unknown barrier is occupied with allow_unknown=false.",
        costmap_payload(cells, 9, 5, 0.1), (1, 2), (7, 2),
        CostmapPolicy(allow_unknown=False),
    ))
    cases.append(case_definition(
        "unknown_allowed", "Unknown barrier is traversable but penalized.",
        costmap_payload(cells, 9, 5, 0.1), (1, 2), (7, 2),
        CostmapPolicy(allow_unknown=True, unknown_cost_penalty=3.0),
    ))

    cells = np.array([[0, 20, 80, 160, 252, 40, 0]], dtype=np.uint8)
    cases.append(case_definition(
        "inflation_costs", "A one-cell corridor makes nonzero inflation costs unavoidable.",
        costmap_payload(cells, 7, 1, 0.2), (0, 0), (6, 0),
        CostmapPolicy(inflation_cost_penalty=2.5),
    ))
    return cases


def definitions() -> list[dict[str, Any]]:
    cases = load_benchmark_cases() + synthetic_cases()
    identifiers = [case["case_id"] for case in cases]
    if len(identifiers) != len(set(identifiers)):
        raise RuntimeError("duplicate golden case id")
    return cases


def make_costmap(payload: dict[str, Any]) -> Costmap2D:
    data = np.asarray(payload["data"], dtype=np.uint8).reshape(
        payload["height"], payload["width"]
    )
    return Costmap2D(
        data,
        float(payload["resolution"]),
        float(payload["origin_x"]),
        float(payload["origin_y"]),
    )


def run_case(case: dict[str, Any]) -> dict[str, Any]:
    inputs = case["input"]
    policy = CostmapPolicy(**inputs["policy"])
    costmap = make_costmap(inputs["costmap"])
    planner_settings = inputs["planner"]
    if planner_settings["correction_factor_provider"] is not None:
        raise ValueError("golden runner only supports deterministic octile mode")
    planner = UPathAStar(
        policy=policy,
        max_heuristic_multiplier=planner_settings["max_heuristic_multiplier"],
        enable_fallback=planner_settings["enable_fallback"],
    )
    result = planner.search(costmap, inputs["start"], inputs["goal"])
    if result.found and not validate_path(costmap, result.path, policy):
        raise RuntimeError(f"{case['case_id']}: Python planner produced an invalid path")
    return {
        "case_id": case["case_id"],
        "found": result.found,
        "reason": result.reason,
        "path_cells": [list(cell) for cell in result.path],
        "path_cost": result.metrics.path_cost,
        "expansions": result.metrics.expansions,
        "heuristic_mode": result.metrics.heuristic_mode,
    }


def assert_repeatable(case: dict[str, Any], repetitions: int) -> dict[str, Any]:
    first = run_case(case)
    first_bytes = canonical_bytes(first)
    for repetition in range(1, repetitions):
        current = run_case(case)
        if canonical_bytes(current) != first_bytes:
            raise AssertionError(
                f"{case['case_id']}: result changed on repetition {repetition + 1}"
            )
    return first


def write_new(path: Path, value: Any) -> None:
    path.write_bytes(canonical_bytes(value))


def generate(output: Path, repetitions: int) -> None:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing golden directory: {output}")
    cases_dir = output / "cases"
    cases_dir.mkdir(parents=True)
    files = []
    results = []
    for case in definitions():
        case["expected"] = assert_repeatable(case, repetitions)
        relative = Path("cases") / f"{case['case_id']}.json"
        write_new(output / relative, case)
        files.append({"case_id": case["case_id"], "file": str(relative),
                      "sha256": sha256_file(output / relative)})
        results.append(case["expected"])
    reference = {"schema_version": SCHEMA_VERSION, "results": results}
    write_new(output / "reference_results.json", reference)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "suite": "Python UPathAStar octile compatibility golden",
        "case_count": len(files),
        "generation_repetitions": repetitions,
        "algorithm_sources": {
            "navigation/astar.py": sha256_file(ROOT / "navigation/astar.py"),
            "navigation/costmap.py": sha256_file(ROOT / "navigation/costmap.py"),
        },
        "comparison": {
            "exact_fields": list(EXACT_FIELDS),
            "path_cost": {
                "absolute_tolerance": COST_ABS_TOLERANCE,
                "relative_tolerance": COST_REL_TOLERANCE,
                "null_must_match": True,
            },
            "ignored_fields": ["search_time_ms", "inference_time_ms"],
        },
        "reference_results": {
            "file": "reference_results.json",
            "sha256": sha256_file(output / "reference_results.json"),
        },
        "cases": files,
    }
    write_new(output / "manifest.json", manifest)


def load_golden(
    golden: Path, *, check_algorithm_sources: bool = True
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest = json.loads((golden / "manifest.json").read_text())
    if manifest["schema_version"] != SCHEMA_VERSION:
        raise ValueError("unsupported golden schema version")
    if check_algorithm_sources:
        for source, expected_hash in manifest["algorithm_sources"].items():
            actual_hash = sha256_file(ROOT / source)
            if actual_hash != expected_hash:
                raise AssertionError(f"algorithm source changed: {source}")
    reference = manifest["reference_results"]
    if sha256_file(golden / reference["file"]) != reference["sha256"]:
        raise AssertionError("reference_results.json hash mismatch")
    cases = []
    for entry in manifest["cases"]:
        path = golden / entry["file"]
        if sha256_file(path) != entry["sha256"]:
            raise AssertionError(f"golden case hash mismatch: {entry['case_id']}")
        case = json.loads(path.read_text())
        if case["case_id"] != entry["case_id"]:
            raise AssertionError(f"case id mismatch in {entry['file']}")
        cases.append(case)
    return manifest, cases


def compare_result(expected: dict[str, Any], actual: dict[str, Any], rules: dict[str, Any]) -> None:
    case_id = expected["case_id"]
    if actual.get("case_id") != case_id:
        raise AssertionError(f"{case_id}: missing or mismatched case_id")
    for field in rules["exact_fields"]:
        if actual.get(field) != expected[field]:
            raise AssertionError(
                f"{case_id}: {field} mismatch: expected {expected[field]!r}, "
                f"got {actual.get(field)!r}"
            )
    expected_cost = expected["path_cost"]
    actual_cost = actual.get("path_cost")
    if expected_cost is None or actual_cost is None:
        if actual_cost is not expected_cost:
            raise AssertionError(
                f"{case_id}: path_cost null mismatch: expected {expected_cost!r}, got {actual_cost!r}"
            )
    elif not math.isclose(
        float(actual_cost), float(expected_cost),
        abs_tol=rules["path_cost"]["absolute_tolerance"],
        rel_tol=rules["path_cost"]["relative_tolerance"],
    ):
        raise AssertionError(
            f"{case_id}: path_cost mismatch: expected {expected_cost!r}, got {actual_cost!r}"
        )


def verify(golden: Path, repetitions: int, *, check_algorithm_sources: bool = True) -> None:
    manifest, cases = load_golden(golden, check_algorithm_sources=check_algorithm_sources)
    for case in cases:
        current = assert_repeatable(case, repetitions)
        compare_result(case["expected"], current, manifest["comparison"])


def compare_candidate(golden: Path, candidate: Path) -> None:
    # Candidate comparison remains useful after the Python implementation moves on:
    # case and reference hashes protect the frozen contract independently.
    manifest, cases = load_golden(golden, check_algorithm_sources=False)
    raw = json.loads(candidate.read_text())
    if raw.get("schema_version") != SCHEMA_VERSION or not isinstance(raw.get("results"), list):
        raise ValueError("candidate must contain schema_version=1 and a results array")
    actual = {result.get("case_id"): result for result in raw["results"]}
    if len(actual) != len(raw["results"]) or None in actual:
        raise AssertionError("candidate case_id values must be present and unique")
    expected_ids = {case["case_id"] for case in cases}
    if set(actual) != expected_ids:
        raise AssertionError(
            f"candidate case ids differ: missing={sorted(expected_ids - set(actual))}, "
            f"extra={sorted(set(actual) - expected_ids)}"
        )
    for case in cases:
        compare_result(case["expected"], actual[case["case_id"]], manifest["comparison"])


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 2:
        raise argparse.ArgumentTypeError("repetitions must be at least 2")
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    generate_parser = subparsers.add_parser("generate")
    generate_parser.add_argument("--output", type=Path, default=DEFAULT_GOLDEN)
    generate_parser.add_argument("--repetitions", type=positive_int, default=5)
    verify_parser = subparsers.add_parser("verify")
    verify_parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    verify_parser.add_argument("--repetitions", type=positive_int, default=5)
    verify_parser.add_argument(
        "--allow-algorithm-source-change", action="store_true",
        help="compare behavior with the frozen golden even if implementation source hashes changed",
    )
    compare_parser = subparsers.add_parser("compare")
    compare_parser.add_argument("--golden", type=Path, default=DEFAULT_GOLDEN)
    compare_parser.add_argument("--candidate", type=Path, required=True)
    args = parser.parse_args()

    if args.command == "generate":
        generate(args.output.resolve(), args.repetitions)
        print(json.dumps({"generated": str(args.output.resolve()), "repetitions": args.repetitions}))
    elif args.command == "verify":
        verify(
            args.golden.resolve(), args.repetitions,
            check_algorithm_sources=not args.allow_algorithm_source_change,
        )
        print(json.dumps({"verified": str(args.golden.resolve()), "repetitions": args.repetitions}))
    else:
        compare_candidate(args.golden.resolve(), args.candidate.resolve())
        print(json.dumps({"matched": str(args.candidate.resolve())}))


if __name__ == "__main__":
    main()
