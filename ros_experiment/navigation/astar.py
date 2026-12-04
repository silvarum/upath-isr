"""ROS-independent full-resolution A* with guarded UPath heuristics."""

from __future__ import annotations

from dataclasses import dataclass, field
import heapq
import itertools
import math
import time
from typing import Callable, Sequence

import numpy as np

from .costmap import Costmap2D, CostmapPolicy, CostmapToUPathAdapter, UPathTask


CancellationCallback = Callable[[], bool]
CorrectionFactorProvider = Callable[[np.ndarray, tuple[int, int]], np.ndarray]


def octile_distance(x: int, y: int, goal_x: int, goal_y: int, resolution: float = 1.0) -> float:
    dx = abs(goal_x - x)
    dy = abs(goal_y - y)
    return (max(dx, dy) + (math.sqrt(2.0) - 1.0) * min(dx, dy)) * resolution


@dataclass
class AStarMetrics:
    expansions: int = 0
    path_cost: float | None = None
    inference_time_ms: float = 0.0
    search_time_ms: float = 0.0
    heuristic_mode: str = "octile"
    heuristic_fallbacks: int = 0
    heuristic_clamps: int = 0
    inference_error: str | None = None


@dataclass
class AStarResult:
    found: bool
    path: list[tuple[int, int]] = field(default_factory=list)
    metrics: AStarMetrics = field(default_factory=AStarMetrics)
    reason: str = ""
    canceled: bool = False

    def path_world(self, costmap: Costmap2D) -> list[tuple[float, float]]:
        return [costmap.map_to_world(x, y) for x, y in self.path]


class _GuardedHeuristic:
    def __init__(
        self,
        costmap: Costmap2D,
        goal: tuple[int, int],
        task: UPathTask | None,
        correction_factors: np.ndarray | None,
        metrics: AStarMetrics,
        max_multiplier: float,
    ) -> None:
        self.costmap = costmap
        self.goal = goal
        self.task = task
        self.correction_factors = correction_factors
        self.metrics = metrics
        self.max_multiplier = max_multiplier
        self._goal_x, self._goal_y = goal
        self._resolution = costmap.resolution
        self._diagonal_adjustment = math.sqrt(2.0) - 1.0

    def __call__(self, x: int, y: int) -> float:
        dx = abs(self._goal_x - x)
        dy = abs(self._goal_y - y)
        if dx < dy:
            dx, dy = dy, dx
        baseline = (dx + self._diagonal_adjustment * dy) * self._resolution
        if baseline == 0.0 or self.task is None or self.correction_factors is None:
            return baseline
        model_x, model_y = self.task.transform.map_to_model(x, y)
        factor = float(self.correction_factors[model_y, model_x])
        if not math.isfinite(factor):
            self.metrics.heuristic_fallbacks += 1
            return baseline
        minimum_factor = 1.0 / self.max_multiplier
        guarded_factor = min(1.0, max(minimum_factor, factor))
        candidate = baseline / guarded_factor
        maximum = baseline * self.max_multiplier
        if factor < minimum_factor or factor > 1.0 or candidate > maximum:
            self.metrics.heuristic_clamps += 1
        if not math.isfinite(candidate) or candidate < 0:
            self.metrics.heuristic_fallbacks += 1
            return baseline
        return min(candidate, maximum)


class UPathAStar:
    """A* whose collision checks always use the original full-resolution costmap."""

    _MOVES = (
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, math.sqrt(2.0)),
        (-1, 1, math.sqrt(2.0)),
        (1, -1, math.sqrt(2.0)),
        (1, 1, math.sqrt(2.0)),
    )

    def __init__(
        self,
        *,
        policy: CostmapPolicy | None = None,
        max_heuristic_multiplier: float = 4.0,
        enable_fallback: bool = True,
    ) -> None:
        if not math.isfinite(max_heuristic_multiplier) or max_heuristic_multiplier < 1.0:
            raise ValueError("max_heuristic_multiplier must be finite and >= 1")
        self.policy = policy or CostmapPolicy()
        self.adapter = CostmapToUPathAdapter(self.policy)
        self.max_heuristic_multiplier = max_heuristic_multiplier
        self.enable_fallback = enable_fallback

    @staticmethod
    def _invalid_result(reason: str) -> AStarResult:
        return AStarResult(found=False, reason=reason)

    def _prepare_heuristic(
        self,
        costmap: Costmap2D,
        start: tuple[int, int],
        goal: tuple[int, int],
        provider: CorrectionFactorProvider | None,
        model_size: int | None,
        metrics: AStarMetrics,
    ) -> _GuardedHeuristic:
        if provider is None:
            metrics.heuristic_mode = "octile"
            return _GuardedHeuristic(
                costmap, goal, None, None, metrics, self.max_heuristic_multiplier
            )
        task = self.adapter.adapt(costmap, start, goal, model_size=model_size)
        started = time.perf_counter_ns()
        try:
            output = np.asarray(provider(task.obstacle_grid, task.model_goal_row_column))
            if output.shape != task.obstacle_grid.shape:
                raise ValueError(
                    f"correction-factor shape {output.shape} != {task.obstacle_grid.shape}"
                )
            if not np.issubdtype(output.dtype, np.number):
                raise ValueError(f"correction-factor dtype must be numeric, got {output.dtype}")
            correction_factors = np.ascontiguousarray(output, dtype=np.float64)
            finite_count = int(np.isfinite(correction_factors).sum())
            if finite_count == 0:
                raise ValueError("correction-factor map has no finite values")
            metrics.heuristic_mode = (
                "upath" if finite_count == correction_factors.size else "upath_partial_fallback"
            )
        except Exception as exc:
            if not self.enable_fallback:
                raise
            correction_factors = None
            metrics.heuristic_mode = "octile_fallback"
            metrics.inference_error = f"{type(exc).__name__}: {exc}"
        finally:
            metrics.inference_time_ms = (time.perf_counter_ns() - started) / 1_000_000.0
        return _GuardedHeuristic(
            costmap,
            goal,
            task if correction_factors is not None else None,
            correction_factors,
            metrics,
            self.max_heuristic_multiplier,
        )

    def search(
        self,
        costmap: Costmap2D,
        start: Sequence[int],
        goal: Sequence[int],
        *,
        correction_factor_provider: CorrectionFactorProvider | None = None,
        model_size: int | None = None,
        cancellation_callback: CancellationCallback | None = None,
    ) -> AStarResult:
        metrics = AStarMetrics()
        try:
            start_xy = costmap.require_cell(start, "start")
        except ValueError as exc:
            return AStarResult(False, metrics=metrics, reason=f"invalid_start: {exc}")
        try:
            goal_xy = costmap.require_cell(goal, "goal")
        except ValueError as exc:
            return AStarResult(False, metrics=metrics, reason=f"invalid_goal: {exc}")

        collision = costmap.collision_mask(self.policy)
        if collision[start_xy[1], start_xy[0]]:
            return AStarResult(False, metrics=metrics, reason="start_in_collision")
        if collision[goal_xy[1], goal_xy[0]]:
            return AStarResult(False, metrics=metrics, reason="goal_in_collision")
        if cancellation_callback is not None and cancellation_callback():
            return AStarResult(False, metrics=metrics, reason="canceled", canceled=True)
        if start_xy == goal_xy:
            metrics.path_cost = 0.0
            return AStarResult(True, [start_xy], metrics, reason="start_equals_goal")

        heuristic = self._prepare_heuristic(
            costmap,
            start_xy,
            goal_xy,
            correction_factor_provider,
            model_size,
            metrics,
        )
        if cancellation_callback is not None and cancellation_callback():
            return AStarResult(False, metrics=metrics, reason="canceled", canceled=True)

        width = costmap.width
        height = costmap.height
        cell_count = width * height
        start_index = start_xy[1] * width + start_xy[0]
        goal_index = goal_xy[1] * width + goal_xy[0]
        collision_cells = collision.tobytes()
        cost_values = costmap.data.tobytes()
        traversal_multipliers = costmap.traversal_multiplier_table(self.policy)
        resolution = costmap.resolution
        g_score = [math.inf] * cell_count
        g_score[start_index] = 0.0
        parents = [-1] * cell_count
        closed = bytearray(cell_count)
        counter = itertools.count()
        open_heap: list[tuple[float, int, float, int]] = [
            (heuristic(*start_xy), next(counter), 0.0, start_index)
        ]
        estimate_for = heuristic
        search_started = time.perf_counter_ns()

        while open_heap:
            if cancellation_callback is not None and cancellation_callback():
                metrics.search_time_ms = (time.perf_counter_ns() - search_started) / 1_000_000.0
                return AStarResult(False, metrics=metrics, reason="canceled", canceled=True)
            _, _, popped_g, cell_index = heapq.heappop(open_heap)
            if closed[cell_index] or popped_g > g_score[cell_index]:
                continue
            closed[cell_index] = 1
            metrics.expansions += 1
            if cell_index == goal_index:
                path = self._reconstruct_flat(parents, start_index, goal_index, width)
                metrics.path_cost = float(g_score[cell_index])
                metrics.search_time_ms = (time.perf_counter_ns() - search_started) / 1_000_000.0
                return AStarResult(True, path, metrics, reason="path_found")

            x = cell_index % width
            y = cell_index // width
            current_g = g_score[cell_index]
            for delta_x, delta_y, geometric_cost in self._MOVES:
                neighbor_x = x + delta_x
                neighbor_y = y + delta_y
                if (
                    neighbor_x < 0
                    or neighbor_x >= width
                    or neighbor_y < 0
                    or neighbor_y >= height
                ):
                    continue
                neighbor_index = neighbor_y * width + neighbor_x
                if collision_cells[neighbor_index] or closed[neighbor_index]:
                    continue
                if delta_x != 0 and delta_y != 0:
                    if (
                        collision_cells[y * width + neighbor_x]
                        or collision_cells[neighbor_y * width + x]
                    ):
                        continue
                edge_cost = (
                    geometric_cost
                    * resolution
                    * traversal_multipliers[cost_values[neighbor_index]]
                )
                tentative = current_g + edge_cost
                if not math.isfinite(tentative):
                    continue
                if tentative >= g_score[neighbor_index]:
                    continue
                g_score[neighbor_index] = tentative
                parents[neighbor_index] = cell_index
                estimate = estimate_for(neighbor_x, neighbor_y)
                if not math.isfinite(estimate) or estimate < 0:
                    metrics.heuristic_fallbacks += 1
                    estimate = octile_distance(
                        neighbor_x, neighbor_y, *goal_xy, costmap.resolution
                    )
                heapq.heappush(
                    open_heap,
                    (tentative + estimate, next(counter), tentative, neighbor_index),
                )

        metrics.search_time_ms = (time.perf_counter_ns() - search_started) / 1_000_000.0
        return AStarResult(False, metrics=metrics, reason="no_path")

    @staticmethod
    def _reconstruct(
        parents: dict[tuple[int, int], tuple[int, int]],
        start: tuple[int, int],
        goal: tuple[int, int],
    ) -> list[tuple[int, int]]:
        current = goal
        path = [current]
        while current != start:
            current = parents[current]
            path.append(current)
        path.reverse()
        return path

    @staticmethod
    def _reconstruct_flat(
        parents: list[int],
        start: int,
        goal: int,
        width: int,
    ) -> list[tuple[int, int]]:
        current = goal
        path = [(current % width, current // width)]
        while current != start:
            current = parents[current]
            path.append((current % width, current // width))
        path.reverse()
        return path


def validate_path(
    costmap: Costmap2D,
    path: Sequence[tuple[int, int]],
    policy: CostmapPolicy | None = None,
) -> bool:
    """Check bounds, collision, adjacency and diagonal corner cutting on the source map."""
    if not path:
        return False
    chosen_policy = policy or CostmapPolicy()
    collision = costmap.collision_mask(chosen_policy)
    previous: tuple[int, int] | None = None
    for cell in path:
        try:
            x, y = costmap.require_cell(cell, "path cell")
        except ValueError:
            return False
        if collision[y, x]:
            return False
        if previous is not None:
            delta_x = x - previous[0]
            delta_y = y - previous[1]
            if max(abs(delta_x), abs(delta_y)) != 1:
                return False
            if delta_x != 0 and delta_y != 0:
                if collision[previous[1], x] or collision[y, previous[0]]:
                    return False
        previous = (x, y)
    return True
