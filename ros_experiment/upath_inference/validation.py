"""Reproducible equivalence check against the original PyTorch call path."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from .fixtures import fixed_examples
from .runtime import CHECKPOINTS, EQUIVALENCE_ATOL, UPathInference, _load_model_class


def _original_prediction(
    size: int,
    grid: np.ndarray,
    goal: tuple[int, int],
    device: str,
    upath_root: Path,
) -> np.ndarray:
    spec = CHECKPOINTS[size]
    model_class = _load_model_class(upath_root)
    model = model_class(skip=True, downsample_steps=spec.downsample_steps, resolution=(size, size))
    state = torch.load(upath_root / "weights" / spec.filename, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval().to(device)
    goal_grid = np.zeros((size, size), dtype=np.float32)
    goal_grid[goal] = 1.0
    model_input = np.stack((grid.astype(np.float32), goal_grid))[None, ...]
    with torch.inference_mode():
        output = (model(torch.from_numpy(model_input).to(device)) + 1.0) / 2.0
    return output[0, 0].cpu().numpy()


def validate_equivalence(
    sizes: Sequence[int], devices: Sequence[str], upath_root: str
) -> dict[str, object]:
    root = Path(upath_root).resolve()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    results: list[dict[str, object]] = []
    for device in devices:
        for size in sizes:
            runtime = UPathInference(size, device=device, upath_root=root)
            for name, grid, goal in fixed_examples(size):
                actual = runtime.predict(grid, goal)
                reference = _original_prediction(size, grid, goal, str(runtime.device), root)
                repeated = runtime.predict(grid, goal)
                equivalence_error = float(np.max(np.abs(actual - reference)))
                repeat_error = float(np.max(np.abs(actual - repeated)))
                passed = equivalence_error <= EQUIVALENCE_ATOL and repeat_error <= EQUIVALENCE_ATOL
                results.append(
                    {
                        "device": str(runtime.device),
                        "size": size,
                        "example": name,
                        "goal": list(goal),
                        "checkpoint_sha256": runtime.checkpoint_sha256,
                        "max_abs_error_vs_original": equivalence_error,
                        "max_abs_error_repeat": repeat_error,
                        "output_shape": list(actual.shape),
                        "output_all_finite": bool(np.isfinite(actual).all()),
                        "passed": passed,
                    }
                )
                if not passed:
                    raise AssertionError(
                        f"equivalence failed for {device}/{size}/{name}: "
                        f"reference={equivalence_error}, repeat={repeat_error}, atol={EQUIVALENCE_ATOL}"
                    )
    return {
        "schema_version": 1,
        "status": "passed",
        "absolute_tolerance": EQUIVALENCE_ATOL,
        "comparison": "new eager interface vs independent original UPathModel forward",
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "results": results,
    }
