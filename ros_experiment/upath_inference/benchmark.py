"""Batch-size-1 end-to-end benchmark for the validated interface."""

from __future__ import annotations

import os
import platform
import resource
import multiprocessing
import queue as queue_module
import subprocess
import sys
import time
import traceback
from typing import Sequence

import numpy as np
import torch

from .fixtures import benchmark_example
from .runtime import UPathInference, percentile


def _rss_kib(field: str) -> int | None:
    try:
        with open("/proc/self/status", encoding="utf-8") as stream:
            for line in stream:
                if line.startswith(field + ":"):
                    return int(line.split()[1])
    except OSError:
        pass
    return None


def _driver_version() -> str | None:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        return None


def benchmark_one(
    size: int,
    device: str,
    *,
    warmup: int,
    iterations: int,
    upath_root: str,
) -> dict[str, object]:
    runtime = UPathInference(size, device=device, upath_root=upath_root)
    grid, goal = benchmark_example(size)
    for _ in range(warmup):
        runtime.predict(grid, goal)
    if runtime.device.type == "cuda":
        torch.cuda.synchronize(runtime.device)
        torch.cuda.reset_peak_memory_stats(runtime.device)
        baseline_allocated = torch.cuda.memory_allocated(runtime.device)
        baseline_reserved = torch.cuda.memory_reserved(runtime.device)
    else:
        baseline_allocated = None
        baseline_reserved = None

    rss_before = _rss_kib("VmRSS")
    latencies_ms: list[float] = []
    for _ in range(iterations):
        started = time.perf_counter_ns()
        runtime.predict(grid, goal)
        elapsed = time.perf_counter_ns() - started
        latencies_ms.append(elapsed / 1_000_000.0)
    if runtime.device.type == "cuda":
        torch.cuda.synchronize(runtime.device)

    memory: dict[str, int | None] = {
        "process_rss_before_bytes": None if rss_before is None else rss_before * 1024,
        "process_peak_rss_bytes": (
            (_rss_kib("VmHWM") or resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
        ),
    }
    if runtime.device.type == "cuda":
        peak_allocated = torch.cuda.max_memory_allocated(runtime.device)
        peak_reserved = torch.cuda.max_memory_reserved(runtime.device)
        memory.update(
            {
                "cuda_baseline_allocated_bytes": baseline_allocated,
                "cuda_peak_allocated_bytes": peak_allocated,
                "cuda_inference_peak_delta_allocated_bytes": peak_allocated - baseline_allocated,
                "cuda_baseline_reserved_bytes": baseline_reserved,
                "cuda_peak_reserved_bytes": peak_reserved,
            }
        )

    return {
        **runtime.metadata(),
        "batch_size": 1,
        "warmup_iterations": warmup,
        "measured_iterations": iterations,
        "latency_scope": "predict(): validation, H2D/D2H transfers, model forward, output checks",
        "latency_ms": {
            "p50": percentile(latencies_ms, 50),
            "p95": percentile(latencies_ms, 95),
            "p99": percentile(latencies_ms, 99),
            "min": min(latencies_ms),
            "max": max(latencies_ms),
        },
        "peak_memory": memory,
    }


def environment_metadata() -> dict[str, object]:
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "torch_cuda_runtime": torch.version.cuda,
        "nvidia_driver": _driver_version(),
        "torch_num_threads": torch.get_num_threads(),
        "torch_interop_threads": torch.get_num_interop_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    }


def _benchmark_worker(queue, arguments: tuple[object, ...]) -> None:
    size, device, warmup, iterations, upath_root, cpu_threads = arguments
    try:
        torch.set_num_threads(int(cpu_threads))
        torch.use_deterministic_algorithms(True)
        if torch.cuda.is_available():
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
        result = benchmark_one(
            int(size),
            str(device),
            warmup=int(warmup),
            iterations=int(iterations),
            upath_root=str(upath_root),
        )
        queue.put((True, result))
    except BaseException:
        queue.put((False, traceback.format_exc()))


def run_benchmarks(
    sizes: Sequence[int],
    devices: Sequence[str],
    *,
    warmup: int,
    iterations: int,
    upath_root: str,
    cpu_threads: int,
) -> dict[str, object]:
    if warmup < 1 or iterations < 3:
        raise ValueError("warmup must be >= 1 and iterations must be >= 3")
    if cpu_threads < 1:
        raise ValueError("cpu_threads must be >= 1")
    torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    context = multiprocessing.get_context("spawn")
    results: list[dict[str, object]] = []
    for device in devices:
        for size in sizes:
            queue = context.Queue()
            process = context.Process(
                target=_benchmark_worker,
                args=(queue, (size, device, warmup, iterations, upath_root, cpu_threads)),
            )
            process.start()
            try:
                succeeded, payload = queue.get(timeout=300)
            except queue_module.Empty as exc:
                process.terminate()
                process.join()
                raise RuntimeError(f"benchmark worker timed out for {device}/{size}") from exc
            process.join(timeout=10)
            if process.is_alive():
                process.terminate()
                process.join()
                raise RuntimeError(f"benchmark worker did not exit for {device}/{size}")
            if not succeeded or process.exitcode != 0:
                raise RuntimeError(
                    f"benchmark worker failed for {device}/{size} (exit {process.exitcode}):\n{payload}"
                )
            results.append(payload)
    return {
        "schema_version": 1,
        "isolation": "one fresh spawned process per device/size result",
        "environment": environment_metadata(),
        "results": results,
    }
