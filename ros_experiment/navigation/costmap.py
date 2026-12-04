"""Nav2-costmap semantics and topology-preserving conversion for UPath."""

from __future__ import annotations

from dataclasses import dataclass
import functools
import math
from typing import Final, Sequence

import numpy as np


FREE_SPACE: Final[int] = 0
INSCRIBED_INFLATED_OBSTACLE: Final[int] = 253
LETHAL_OBSTACLE: Final[int] = 254
NO_INFORMATION: Final[int] = 255
SUPPORTED_MODEL_SIZES: Final[frozenset[int]] = frozenset((64, 128))


@functools.lru_cache(maxsize=None)
def _traversal_multiplier_table(policy: "CostmapPolicy") -> tuple[float, ...]:
    """Return exact scalar-policy costs indexed by the uint8 cell value."""
    normalizer = float(INSCRIBED_INFLATED_OBSTACLE - 1)
    return tuple(
        1.0 + policy.unknown_cost_penalty
        if value == NO_INFORMATION
        else 1.0
        + policy.inflation_cost_penalty
        * (min(value, INSCRIBED_INFLATED_OBSTACLE - 1) / normalizer)
        for value in range(NO_INFORMATION + 1)
    )


def _cell_xy(cell: Sequence[int], name: str) -> tuple[int, int]:
    try:
        length = len(cell)
    except TypeError as exc:
        raise ValueError(f"{name} must contain exactly (x, y)") from exc
    if length != 2:
        raise ValueError(f"{name} must contain exactly (x, y)")
    values: list[int] = []
    for value in cell:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} coordinates must be integers")
        values.append(int(value))
    return values[0], values[1]


@dataclass(frozen=True)
class CostmapPolicy:
    """Collision and cost policy matching common Nav2 cost conventions."""

    allow_unknown: bool = False
    collision_threshold: int = INSCRIBED_INFLATED_OBSTACLE
    inflation_cost_penalty: float = 2.0
    unknown_cost_penalty: float = 3.0
    additional_footprint_radius_m: float = 0.0

    def __post_init__(self) -> None:
        if not 1 <= self.collision_threshold <= LETHAL_OBSTACLE:
            raise ValueError("collision_threshold must be in [1, 254]")
        for name, value in (
            ("inflation_cost_penalty", self.inflation_cost_penalty),
            ("unknown_cost_penalty", self.unknown_cost_penalty),
            ("additional_footprint_radius_m", self.additional_footprint_radius_m),
        ):
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")


@dataclass(frozen=True)
class Costmap2D:
    """Axis-aligned Nav2-style costmap; data is indexed as [map_y, map_x]."""

    data: np.ndarray
    resolution: float
    origin_x: float = 0.0
    origin_y: float = 0.0

    def __post_init__(self) -> None:
        raw = np.asarray(self.data)
        if raw.ndim != 2 or raw.shape[0] < 1 or raw.shape[1] < 1:
            raise ValueError(f"costmap data must be non-empty 2-D [H,W], got {raw.shape}")
        if not np.issubdtype(raw.dtype, np.integer):
            raise ValueError(f"costmap data must use an integer dtype, got {raw.dtype}")
        if raw.min() < 0 or raw.max() > NO_INFORMATION:
            raise ValueError("costmap values must be in [0,255]")
        if not math.isfinite(self.resolution) or self.resolution <= 0:
            raise ValueError("resolution must be finite and positive")
        if not math.isfinite(self.origin_x) or not math.isfinite(self.origin_y):
            raise ValueError("costmap origin must be finite")
        frozen = np.ascontiguousarray(raw, dtype=np.uint8)
        frozen.setflags(write=False)
        object.__setattr__(self, "data", frozen)

    @property
    def height(self) -> int:
        return int(self.data.shape[0])

    @property
    def width(self) -> int:
        return int(self.data.shape[1])

    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    def map_to_world(self, x: int, y: int) -> tuple[float, float]:
        x, y = _cell_xy((x, y), "map cell")
        if not self.in_bounds(x, y):
            raise ValueError(f"map cell {(x, y)} is outside {self.width}x{self.height}")
        return (
            self.origin_x + (x + 0.5) * self.resolution,
            self.origin_y + (y + 0.5) * self.resolution,
        )

    def world_to_map(self, world_x: float, world_y: float) -> tuple[int, int] | None:
        if not math.isfinite(world_x) or not math.isfinite(world_y):
            raise ValueError("world coordinates must be finite")
        upper_x = self.origin_x + self.width * self.resolution
        upper_y = self.origin_y + self.height * self.resolution
        if not (self.origin_x <= world_x < upper_x and self.origin_y <= world_y < upper_y):
            return None
        x = math.floor((world_x - self.origin_x) / self.resolution)
        y = math.floor((world_y - self.origin_y) / self.resolution)
        return (x, y) if self.in_bounds(x, y) else None

    def require_cell(self, cell: Sequence[int], name: str) -> tuple[int, int]:
        x, y = _cell_xy(cell, name)
        if not self.in_bounds(x, y):
            raise ValueError(f"{name} {(x, y)} is outside {self.width}x{self.height}")
        return x, y

    def collision_mask(self, policy: CostmapPolicy) -> np.ndarray:
        unknown = self.data == NO_INFORMATION
        occupied = np.logical_and(self.data >= policy.collision_threshold, ~unknown)
        if not policy.allow_unknown:
            occupied = np.logical_or(occupied, unknown)
        radius_cells = math.ceil(policy.additional_footprint_radius_m / self.resolution)
        if radius_cells == 0:
            return np.ascontiguousarray(occupied)
        dilated = occupied.copy()
        for delta_y in range(-radius_cells, radius_cells + 1):
            for delta_x in range(-radius_cells, radius_cells + 1):
                if math.hypot(delta_x, delta_y) * self.resolution > policy.additional_footprint_radius_m:
                    continue
                source_y0 = max(0, -delta_y)
                source_y1 = min(self.height, self.height - delta_y)
                source_x0 = max(0, -delta_x)
                source_x1 = min(self.width, self.width - delta_x)
                target_y0 = source_y0 + delta_y
                target_y1 = source_y1 + delta_y
                target_x0 = source_x0 + delta_x
                target_x1 = source_x1 + delta_x
                dilated[target_y0:target_y1, target_x0:target_x1] |= occupied[
                    source_y0:source_y1, source_x0:source_x1
                ]
        return np.ascontiguousarray(dilated)

    def traversal_multiplier(self, x: int, y: int, policy: CostmapPolicy) -> float:
        return _traversal_multiplier_table(policy)[int(self.data[y, x])]

    @staticmethod
    def traversal_multiplier_table(policy: CostmapPolicy) -> tuple[float, ...]:
        """Return the immutable lookup table used by scalar and planner access."""
        return _traversal_multiplier_table(policy)


@dataclass(frozen=True)
class ModelGridTransform:
    """Aspect-preserving mapping between full map cells and the square model grid."""

    source_width: int
    source_height: int
    model_size: int
    content_width: int
    content_height: int
    offset_x: int
    offset_y: int

    def map_to_model(self, x: int, y: int) -> tuple[int, int]:
        if not (0 <= x < self.source_width and 0 <= y < self.source_height):
            raise ValueError(f"map cell {(x, y)} is outside transform source")
        model_x = self.offset_x + min(
            self.content_width - 1, int((x + 0.5) * self.content_width / self.source_width)
        )
        model_y = self.offset_y + min(
            self.content_height - 1, int((y + 0.5) * self.content_height / self.source_height)
        )
        return model_x, model_y

    def model_to_map_bounds(self, model_x: int, model_y: int) -> tuple[int, int, int, int] | None:
        local_x = model_x - self.offset_x
        local_y = model_y - self.offset_y
        if not (0 <= local_x < self.content_width and 0 <= local_y < self.content_height):
            return None
        x0 = math.floor(local_x * self.source_width / self.content_width)
        x1 = math.ceil((local_x + 1) * self.source_width / self.content_width)
        y0 = math.floor(local_y * self.source_height / self.content_height)
        y1 = math.ceil((local_y + 1) * self.source_height / self.content_height)
        return x0, min(x1, self.source_width), y0, min(y1, self.source_height)


@dataclass(frozen=True)
class UPathTask:
    obstacle_grid: np.ndarray
    start_map: tuple[int, int]
    goal_map: tuple[int, int]
    start_model: tuple[int, int]
    goal_model: tuple[int, int]
    transform: ModelGridTransform

    @property
    def model_goal_row_column(self) -> tuple[int, int]:
        return self.goal_model[1], self.goal_model[0]


class CostmapToUPathAdapter:
    """Convert full-resolution collision semantics to a UPath model task."""

    def __init__(self, policy: CostmapPolicy | None = None) -> None:
        self.policy = policy or CostmapPolicy()

    @staticmethod
    def choose_model_size(costmap: Costmap2D) -> int:
        return 64 if max(costmap.width, costmap.height) <= 64 else 128

    @staticmethod
    def _transform(costmap: Costmap2D, model_size: int) -> ModelGridTransform:
        if model_size not in SUPPORTED_MODEL_SIZES:
            raise ValueError(f"model_size must be one of {sorted(SUPPORTED_MODEL_SIZES)}")
        scale = min(model_size / costmap.width, model_size / costmap.height)
        content_width = max(1, min(model_size, round(costmap.width * scale)))
        content_height = max(1, min(model_size, round(costmap.height * scale)))
        return ModelGridTransform(
            source_width=costmap.width,
            source_height=costmap.height,
            model_size=model_size,
            content_width=content_width,
            content_height=content_height,
            offset_x=(model_size - content_width) // 2,
            offset_y=(model_size - content_height) // 2,
        )

    def adapt(
        self,
        costmap: Costmap2D,
        start: Sequence[int],
        goal: Sequence[int],
        *,
        model_size: int | None = None,
    ) -> UPathTask:
        start_xy = costmap.require_cell(start, "start")
        goal_xy = costmap.require_cell(goal, "goal")
        chosen_size = model_size or self.choose_model_size(costmap)
        transform = self._transform(costmap, chosen_size)
        collision = costmap.collision_mask(self.policy)
        model_grid = np.ones((chosen_size, chosen_size), dtype=np.uint8)

        model_x = np.arange(transform.content_width, dtype=np.int64)
        model_y = np.arange(transform.content_height, dtype=np.int64)
        x0 = model_x * transform.source_width // transform.content_width
        x1 = ((model_x + 1) * transform.source_width + transform.content_width - 1) // transform.content_width
        y0 = model_y * transform.source_height // transform.content_height
        y1 = ((model_y + 1) * transform.source_height + transform.content_height - 1) // transform.content_height

        # Integral image computes the exact occupied-cell count in every source
        # rectangle without one Python/NumPy call per model cell. A model cell is
        # blocked only if every source cell is blocked, preserving narrow passages.
        occupied_prefix = np.pad(
            np.cumsum(np.cumsum(collision, axis=0, dtype=np.int64), axis=1, dtype=np.int64),
            ((1, 0), (1, 0)),
        )
        blocked_counts = (
            occupied_prefix[y1[:, None], x1[None, :]]
            - occupied_prefix[y0[:, None], x1[None, :]]
            - occupied_prefix[y1[:, None], x0[None, :]]
            + occupied_prefix[y0[:, None], x0[None, :]]
        )
        rectangle_areas = (y1 - y0)[:, None] * (x1 - x0)[None, :]
        model_grid[
            transform.offset_y : transform.offset_y + transform.content_height,
            transform.offset_x : transform.offset_x + transform.content_width,
        ] = blocked_counts == rectangle_areas

        start_model = transform.map_to_model(*start_xy)
        goal_model = transform.map_to_model(*goal_xy)
        if not collision[start_xy[1], start_xy[0]]:
            model_grid[start_model[1], start_model[0]] = 0
        if not collision[goal_xy[1], goal_xy[0]]:
            model_grid[goal_model[1], goal_model[0]] = 0
        model_grid = np.ascontiguousarray(model_grid)
        model_grid.setflags(write=False)
        return UPathTask(
            obstacle_grid=model_grid,
            start_map=start_xy,
            goal_map=goal_xy,
            start_model=start_model,
            goal_model=goal_model,
            transform=transform,
        )

    def adapt_world(
        self,
        costmap: Costmap2D,
        start_world: tuple[float, float],
        goal_world: tuple[float, float],
        *,
        model_size: int | None = None,
    ) -> UPathTask:
        start = costmap.world_to_map(*start_world)
        goal = costmap.world_to_map(*goal_world)
        if start is None:
            raise ValueError(f"start world coordinate {start_world} is outside costmap")
        if goal is None:
            raise ValueError(f"goal world coordinate {goal_world} is outside costmap")
        return self.adapt(costmap, start, goal, model_size=model_size)
