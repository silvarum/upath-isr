"""Validated PyTorch runtime for the unmodified UPath architecture."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib.util
import math
import os
from pathlib import Path
import sys
import time
from typing import Final, Sequence

import numpy as np
import torch


EQUIVALENCE_ATOL: Final[float] = 1e-6


@dataclass(frozen=True)
class CheckpointSpec:
    size: int
    filename: str
    sha256: str
    downsample_steps: int


CHECKPOINTS: Final[dict[int, CheckpointSpec]] = {
    64: CheckpointSpec(
        size=64,
        filename="UPath_64x64",
        sha256="812456926c028397766be145c6f831720ae35af9c313f276034631b56ce02205",
        downsample_steps=3,
    ),
    128: CheckpointSpec(
        size=128,
        filename="UPath_128x128",
        sha256="dcb49a0e05066cf4df0e1c5267300171e41e1bee654bf28af725f828cba19ca3",
        downsample_steps=4,
    ),
}


class UPathInputError(ValueError):
    """Raised when an input cannot represent a supported UPath task."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_model_class(upath_root: Path):
    """Load the original model source without copying or altering its architecture."""
    model_path = upath_root / "planners" / "model.py"
    if not model_path.is_file():
        raise FileNotFoundError(f"Original UPath model source is missing: {model_path}")
    module_name = "_upath_original_model"
    spec = importlib.util.spec_from_file_location(module_name, model_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import original UPath model from {model_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module.UPathModel


def resolve_device(device: str) -> torch.device:
    """Resolve an explicit CPU or CUDA device; never silently fall back."""
    if device == "cpu":
        return torch.device("cpu")
    if device == "cuda":
        device = "cuda:0"
    if not device.startswith("cuda:"):
        raise UPathInputError("device must be 'cpu', 'cuda', or 'cuda:<index>'")
    try:
        index_text = device.split(":", 1)[1]
        index = int(index_text)
    except (ValueError, IndexError) as exc:
        raise UPathInputError("CUDA device must use an integer index") from exc
    if index < 0:
        raise UPathInputError("CUDA device index must be non-negative")
    if not torch.cuda.is_available():
        raise RuntimeError(f"{device} requested, but CUDA is unavailable")
    count = torch.cuda.device_count()
    if index >= count:
        raise RuntimeError(f"{device} requested, but only {count} CUDA device(s) are visible")
    return torch.device(device)


def _normalize_goal(goal: Sequence[int], size: int) -> tuple[int, int]:
    try:
        goal_length = len(goal)
    except TypeError as exc:
        raise UPathInputError("goal must contain exactly (row, column)") from exc
    if isinstance(goal, (str, bytes)) or goal_length != 2:
        raise UPathInputError("goal must contain exactly (row, column)")
    values: list[int] = []
    for value in goal:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise UPathInputError("goal coordinates must be integers")
        values.append(int(value))
    row, column = values
    if not (0 <= row < size and 0 <= column < size):
        raise UPathInputError(f"goal {(row, column)} is outside a {size}x{size} grid")
    return row, column


def validate_grid(obstacle_grid: np.ndarray) -> np.ndarray:
    grid = np.asarray(obstacle_grid)
    if grid.ndim != 2:
        raise UPathInputError(f"obstacle_grid must be 2-D [H,W], got shape {grid.shape}")
    if grid.shape[0] != grid.shape[1] or grid.shape[0] not in CHECKPOINTS:
        supported = ", ".join(f"{size}x{size}" for size in CHECKPOINTS)
        raise UPathInputError(f"unsupported grid shape {grid.shape}; supported shapes: {supported}")
    if not (np.issubdtype(grid.dtype, np.number) or np.issubdtype(grid.dtype, np.bool_)):
        raise UPathInputError(f"obstacle_grid must be numeric or boolean, got {grid.dtype}")
    if not np.isfinite(grid).all():
        raise UPathInputError("obstacle_grid contains NaN or Inf")
    if not np.logical_or(grid == 0, grid == 1).all():
        raise UPathInputError("obstacle_grid must be binary: 0=free, 1=obstacle")
    return np.ascontiguousarray(grid, dtype=np.float32)


class UPathInference:
    """Single-task UPath inference with strict checkpoint and input validation."""

    def __init__(
        self,
        size: int,
        *,
        device: str = "cpu",
        upath_root: str | os.PathLike[str] | None = None,
        checkpoint_path: str | os.PathLike[str] | None = None,
        use_cuda_graph: bool = False,
        output_validation: str | None = None,
        cpu_execution_mode: str = "eager",
    ) -> None:
        self.output_validation = (
            output_validation if output_validation is not None
            else os.environ.get("UPATH_OUTPUT_VALIDATION", "numpy")
        )
        if self.output_validation not in ("torch", "numpy"):
            raise UPathInputError("output_validation must be 'torch' or 'numpy'")
        if cpu_execution_mode not in ("eager", "torchscript"):
            raise UPathInputError("cpu_execution_mode must be 'eager' or 'torchscript'")
        if (
            isinstance(size, (bool, np.bool_))
            or not isinstance(size, (int, np.integer))
            or int(size) not in CHECKPOINTS
        ):
            raise UPathInputError(f"size must be one of {sorted(CHECKPOINTS)}")
        self.spec = CHECKPOINTS[int(size)]
        self.upath_root = Path(
            upath_root or os.environ.get("UPATH_ROOT") or Path(__file__).resolve().parents[2] / "UPath"
        ).resolve()
        self.device = resolve_device(device)
        if cpu_execution_mode != "eager" and self.device.type != "cpu":
            raise UPathInputError("cpu_execution_mode='torchscript' requires CPU")
        self.cpu_execution_mode = cpu_execution_mode
        self.checkpoint_path = (Path(checkpoint_path).resolve() if checkpoint_path
                                else self.upath_root / "weights" / self.spec.filename)
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint is missing: {self.checkpoint_path}")
        self.checkpoint_sha256 = _sha256(self.checkpoint_path)
        if self.checkpoint_sha256 != self.spec.sha256:
            raise RuntimeError(
                f"Checkpoint SHA-256 mismatch for {self.checkpoint_path}: "
                f"expected {self.spec.sha256}, got {self.checkpoint_sha256}"
            )

        model_class = _load_model_class(self.upath_root)
        self.model = model_class(
            skip=True,
            downsample_steps=self.spec.downsample_steps,
            resolution=(size, size),
        )
        state = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        if not isinstance(state, dict) or not state:
            raise RuntimeError("Checkpoint is not a non-empty state_dict")
        for name, tensor in state.items():
            if not isinstance(tensor, torch.Tensor) or not torch.isfinite(tensor).all().item():
                raise RuntimeError(f"Checkpoint tensor {name!r} is invalid or non-finite")
        self.model.load_state_dict(state, strict=True)
        self.model.eval().to(self.device)
        self._cpu_model = None
        if self.cpu_execution_mode == "torchscript":
            # Fixed input shape, eval mode and immutable weights allow removal
            # of Python/module dispatch and folding of positional embeddings.
            # Keep the same FP32 kernels: optimize_for_inference can select
            # different convolution kernels and exceed the equivalence bound.
            example = torch.zeros((1, 2, self.size, self.size), dtype=torch.float32)
            with torch.inference_mode():
                traced = torch.jit.trace(self.model, example, check_trace=False)
                self._cpu_model = torch.jit.freeze(traced.eval())
        self.use_cuda_graph = bool(use_cuda_graph and self.device.type == "cuda")
        self._graph = None
        if self.use_cuda_graph:
            self._capture_cuda_graph()

    def _capture_cuda_graph(self) -> None:
        # Graph replay requires stable tensor addresses and a fixed input shape.
        self._graph_input = torch.zeros(
            (1, 2, self.size, self.size), device=self.device, dtype=torch.float32
        )
        warmup_stream = torch.cuda.Stream(device=self.device)
        warmup_stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(warmup_stream), torch.inference_mode():
            for _ in range(5):
                (self.model(self._graph_input) + 1.0) / 2.0
        torch.cuda.current_stream(self.device).wait_stream(warmup_stream)
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph), torch.inference_mode():
            self._graph_output = (self.model(self._graph_input) + 1.0) / 2.0

    def _forward(self, model_input: torch.Tensor) -> torch.Tensor:
        if self._graph is None:
            with torch.inference_mode():
                model = self._cpu_model if self._cpu_model is not None else self.model
                return (model(model_input) + 1.0) / 2.0
        with torch.inference_mode():
            self._graph_input.copy_(model_input)
            self._graph.replay()
        return self._graph_output

    @property
    def size(self) -> int:
        return self.spec.size

    def prepare_input(
        self, obstacle_grid: np.ndarray, goal: Sequence[int]
    ) -> torch.Tensor:
        grid = validate_grid(obstacle_grid)
        if grid.shape != (self.size, self.size):
            raise UPathInputError(
                f"runtime for {self.size}x{self.size} cannot process grid shape {grid.shape}"
            )
        row, column = _normalize_goal(goal, self.size)
        if grid[row, column] != 0:
            raise UPathInputError(f"goal {(row, column)} lies on an obstacle")
        goal_grid = np.zeros_like(grid, dtype=np.float32)
        goal_grid[row, column] = 1.0
        model_input = np.stack((grid, goal_grid), axis=0)[None, ...]
        return torch.from_numpy(model_input).to(self.device)

    def predict(self, obstacle_grid: np.ndarray, goal: Sequence[int]) -> np.ndarray:
        model_input = self.prepare_input(obstacle_grid, goal)
        output = self._forward(model_input)
        return self._validated_output(output)

    def predict_timed(
        self, obstacle_grid: np.ndarray, goal: Sequence[int]
    ) -> tuple[np.ndarray, dict[str, float]]:
        """Measure each stage; CUDA synchronization makes forward timing meaningful."""
        started = time.perf_counter_ns()
        model_input = self.prepare_input(obstacle_grid, goal)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        prepared = time.perf_counter_ns()
        output = self._forward(model_input)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        forwarded = time.perf_counter_ns()
        output_timings: dict[str, float] = {}
        factors = self._validated_output(output, timings=output_timings)
        finished = time.perf_counter_ns()
        output_prep_ms = (finished - forwarded) / 1_000_000.0
        output_timings["model_output_other_time_ms"] = output_prep_ms - sum(output_timings.values())
        return factors, {
            "model_input_prep_time_ms": (prepared - started) / 1_000_000.0,
            "model_forward_time_ms": (forwarded - prepared) / 1_000_000.0,
            "model_output_prep_time_ms": output_prep_ms,
            "model_inference_total_time_ms": (finished - started) / 1_000_000.0,
            **output_timings,
        }

    def _validated_output(
        self, output: torch.Tensor, *, timings: dict[str, float] | None = None
    ) -> np.ndarray:
        expected = (1, 1, self.size, self.size)
        if tuple(output.shape) != expected:
            raise RuntimeError(f"model output shape {tuple(output.shape)} != expected {expected}")
        # Wall-clock boundaries only: keep the existing implicit synchronization
        # of .item() and .cpu(), without adding any CUDA synchronizations.
        started = time.perf_counter_ns() if timings is not None else 0
        if self.output_validation == "torch" and not torch.isfinite(output).all().item():
            raise RuntimeError("model output contains NaN or Inf")
        finite_checked = time.perf_counter_ns() if timings is not None else 0
        correction_factors = output[0, 0].detach().cpu().numpy()
        transferred = time.perf_counter_ns() if timings is not None else 0
        # Check before casting too, preserving the original model-output error
        # and the separate post-transfer error for overflow during dtype conversion.
        if self.output_validation == "numpy" and not np.isfinite(correction_factors).all():
            raise RuntimeError("model output contains NaN or Inf")
        if correction_factors.dtype != np.float32:
            correction_factors = correction_factors.astype(np.float32, copy=False)
        if not np.isfinite(correction_factors).all():
            raise RuntimeError("correction-factor map contains NaN or Inf after transfer")
        lower = float(correction_factors.min())
        upper = float(correction_factors.max())
        if lower < -EQUIVALENCE_ATOL or upper > 1.0 + EQUIVALENCE_ATOL:
            raise RuntimeError(f"correction-factor range [{lower}, {upper}] is outside [0,1]")
        correction_factors = np.ascontiguousarray(correction_factors)
        if timings is not None:
            checked = time.perf_counter_ns()
            timings.update({
                "model_output_torch_finite_time_ms":
                    (finite_checked - started) / 1_000_000.0 if self.output_validation == "torch" else 0.0,
                "model_output_cpu_numpy_time_ms": (transferred - finite_checked) / 1_000_000.0,
                "model_output_numpy_checks_time_ms": (checked - transferred) / 1_000_000.0,
            })
        return correction_factors

    def metadata(self) -> dict[str, object]:
        cuda_name = None
        if self.device.type == "cuda":
            cuda_name = torch.cuda.get_device_name(self.device)
        return {
            "format": "pytorch_eager_state_dict",
            "execution_mode": ("cuda_graph" if self.use_cuda_graph else
                               "torchscript_frozen" if self._cpu_model is not None else "eager"),
            "cpu_execution_mode": self.cpu_execution_mode,
            "output_validation": self.output_validation,
            "size": self.size,
            "device": str(self.device),
            "device_name": cuda_name or "CPU",
            "checkpoint": str(self.checkpoint_path),
            "checkpoint_sha256": self.checkpoint_sha256,
            "torch": torch.__version__,
            "torch_cuda_runtime": torch.version.cuda,
            "equivalence_atol": EQUIVALENCE_ATOL,
        }


def percentile(values: Sequence[float], q: float) -> float:
    if not values or not math.isfinite(q):
        raise ValueError("percentile requires finite q and non-empty values")
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))
