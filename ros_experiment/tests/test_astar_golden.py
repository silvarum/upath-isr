from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/astar_golden.py"
GOLDEN = ROOT / "artifacts/golden/upath_astar_python_v1"


class AStarGoldenTests(unittest.TestCase):
    def run_tool(self, *arguments: str, expected_returncode: int = 0) -> subprocess.CompletedProcess:
        result = subprocess.run(
            [sys.executable, str(SCRIPT), *arguments],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self.assertEqual(result.returncode, expected_returncode, result.stdout + result.stderr)
        return result

    def test_committed_golden_is_repeatable(self) -> None:
        self.run_tool(
            "verify", "--golden", str(GOLDEN), "--repetitions", "3",
            "--allow-algorithm-source-change",
        )

    def test_reference_results_match_comparator(self) -> None:
        self.run_tool(
            "compare", "--golden", str(GOLDEN),
            "--candidate", str(GOLDEN / "reference_results.json"),
        )

    def test_comparator_rejects_exact_field_change(self) -> None:
        candidate = json.loads((GOLDEN / "reference_results.json").read_text())
        candidate["results"][0]["expansions"] += 1
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "candidate.json"
            path.write_text(json.dumps(candidate))
            result = self.run_tool(
                "compare", "--golden", str(GOLDEN), "--candidate", str(path),
                expected_returncode=1,
            )
            self.assertIn("expansions mismatch", result.stderr)

    def test_cost_tolerance_is_explicitly_applied(self) -> None:
        candidate = json.loads((GOLDEN / "reference_results.json").read_text())
        result = next(item for item in candidate["results"] if item["path_cost"] is not None)
        result["path_cost"] += 0.5e-9
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "candidate.json"
            path.write_text(json.dumps(candidate))
            self.run_tool("compare", "--golden", str(GOLDEN), "--candidate", str(path))

    def test_comparator_rejects_cost_outside_tolerance(self) -> None:
        candidate = json.loads((GOLDEN / "reference_results.json").read_text())
        result = next(item for item in candidate["results"] if item["path_cost"] is not None)
        result["path_cost"] += 2e-9
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "candidate.json"
            path.write_text(json.dumps(candidate))
            result = self.run_tool(
                "compare", "--golden", str(GOLDEN), "--candidate", str(path),
                expected_returncode=1,
            )
            self.assertIn("path_cost mismatch", result.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
