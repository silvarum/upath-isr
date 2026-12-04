# Python UPathAStar compatibility golden v1

This directory is a frozen, self-contained behavioral reference for the current
octile-mode Python `navigation.UPathAStar`. It was generated without a learned
correction-factor provider. Existing benchmark results were read, not modified.

## Contents

- `manifest.json`: schema version, source hashes, per-case hashes and comparison rules.
- `cases/*.json`: complete costmap input, `CostmapPolicy`, start/goal, planner settings,
  provenance and expected result.
- `reference_results.json`: candidate-shaped expected output for all cases.

The suite contains the preserved `open`, `narrow` and `topology` costmaps plus
occupied start, occupied goal, no path, forbidden diagonal corner cutting,
unknown blocked/allowed and nonzero inflation-cost cases.

## Reproduce and verify

Run from `ros_experiment/` with the Python environment active:

```bash
python scripts/astar_golden.py verify \
  --golden artifacts/golden/upath_astar_python_v1 --repetitions 5
```

`verify` checks file hashes, checks that `navigation/astar.py` and
`navigation/costmap.py` still have the captured hashes, reruns every case and
requires all repetitions to produce the same behavioral result. Runtime timing
fields are intentionally excluded.

Generation refuses to overwrite an existing directory:

```bash
python scripts/astar_golden.py generate \
  --output artifacts/golden/upath_astar_python_v2 --repetitions 5
```

Use a new versioned directory when intentionally accepting changed Python behavior.

## Compare a C++ candidate

The C++ runner should emit one JSON document shaped like `reference_results.json`:

```json
{"schema_version":1,"results":[{"case_id":"benchmark_open","found":true,
"reason":"path_found","path_cells":[[50,50]],"path_cost":0.0,
"expansions":1,"heuristic_mode":"octile"}]}
```

All ten case IDs must be present exactly once. Compare it with:

```bash
python scripts/astar_golden.py compare \
  --golden artifacts/golden/upath_astar_python_v1 \
  --candidate /path/to/cpp_results.json
```

The comparator requires exact equality for `found`, `reason`, the full discrete
`path_cells`, `expansions` and `heuristic_mode`. `path_cost` uses
`abs_tol=1e-9` and `rel_tol=1e-12`; `null` must match exactly. Exact paths and
expansion counts require the C++ port to preserve move order, priority-queue
ordering, insertion-order tie breaking, the strict `tentative >= g_score` rule
and IEEE-754 double calculations. Candidate comparison does not depend on the
current Python source hashes, so the frozen reference remains usable after the
Python implementation changes.
