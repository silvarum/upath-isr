from __future__ import annotations

import math
import os
from pathlib import Path
import unittest

import numpy as np

from ros_experiment.navigation import (
    Costmap2D,
    CostmapPolicy,
    CostmapToUPathAdapter,
    UPathAStar,
    validate_path,
)
from ros_experiment.navigation.costmap import (
    INSCRIBED_INFLATED_OBSTACLE,
    LETHAL_OBSTACLE,
    NO_INFORMATION,
)
from ros_experiment.upath_inference import UPathInference


UPATH_ROOT = Path(os.environ.get("UPATH_ROOT", str(Path(__file__).resolve().parents[2] / "UPath")))


class CostmapAdapterTests(unittest.TestCase):
    def test_world_map_round_trip_for_cell_centers(self) -> None:
        costmap = Costmap2D(
            np.zeros((37, 91), dtype=np.uint8),
            resolution=0.05,
            origin_x=-3.25,
            origin_y=7.75,
        )
        for y in range(costmap.height):
            for x in range(costmap.width):
                cell = (x, y)
                self.assertEqual(costmap.world_to_map(*costmap.map_to_world(*cell)), cell)
        self.assertIsNone(costmap.world_to_map(costmap.origin_x - 0.001, costmap.origin_y))
        self.assertIsNone(costmap.world_to_map(costmap.origin_x, costmap.origin_y - 0.001))
        self.assertIsNone(
            costmap.world_to_map(
                costmap.origin_x + costmap.width * costmap.resolution,
                costmap.origin_y,
            )
        )
        self.assertIsNone(
            costmap.world_to_map(
                costmap.origin_x,
                costmap.origin_y + costmap.height * costmap.resolution,
            )
        )

    def test_cost_classes_and_unknown_policy(self) -> None:
        values = np.array(
            [[0, 1, 127, 252, INSCRIBED_INFLATED_OBSTACLE, LETHAL_OBSTACLE, NO_INFORMATION]],
            dtype=np.uint8,
        )
        costmap = Costmap2D(values, resolution=0.1)
        blocked = costmap.collision_mask(CostmapPolicy())
        np.testing.assert_array_equal(
            blocked,
            np.array([[False, False, False, False, True, True, True]]),
        )
        allow_unknown = costmap.collision_mask(CostmapPolicy(allow_unknown=True))
        self.assertFalse(bool(allow_unknown[0, -1]))
        self.assertGreater(
            costmap.traversal_multiplier(3, 0, CostmapPolicy()),
            costmap.traversal_multiplier(0, 0, CostmapPolicy()),
        )

    def test_traversal_lookup_matches_scalar_costs(self) -> None:
        values = np.arange(256, dtype=np.uint8).reshape(1, 256)
        costmap = Costmap2D(values, resolution=0.1)
        policy = CostmapPolicy(allow_unknown=True, inflation_cost_penalty=2.75)
        table = costmap.traversal_multiplier_table(policy)
        self.assertIs(table, costmap.traversal_multiplier_table(policy))
        self.assertEqual(len(table), 256)
        for value in range(256):
            expected = (
                1.0 + policy.unknown_cost_penalty
                if value == NO_INFORMATION
                else 1.0
                + policy.inflation_cost_penalty
                * (min(value, INSCRIBED_INFLATED_OBSTACLE - 1) / 252.0)
            )
            self.assertEqual(table[value], expected)
            self.assertEqual(table[value], costmap.traversal_multiplier(value, 0, policy))

    def test_additional_footprint_radius_dilates_collision_mask(self) -> None:
        cells = np.zeros((9, 9), dtype=np.uint8)
        cells[4, 4] = LETHAL_OBSTACLE
        costmap = Costmap2D(cells, resolution=0.1)
        policy = CostmapPolicy(additional_footprint_radius_m=0.11)
        blocked = costmap.collision_mask(policy)
        self.assertTrue(blocked[4, 4])
        self.assertTrue(blocked[4, 3])
        self.assertTrue(blocked[3, 4])
        self.assertFalse(blocked[3, 3])

    def test_arbitrary_shape_letterbox_and_coordinate_mapping(self) -> None:
        costmap = Costmap2D(np.zeros((23, 157), dtype=np.uint8), 0.07, -1.0, 2.0)
        adapter = CostmapToUPathAdapter()
        for size in (64, 128):
            task = adapter.adapt(costmap, (0, 0), (156, 22), model_size=size)
            self.assertEqual(task.obstacle_grid.shape, (size, size))
            self.assertEqual(task.obstacle_grid.dtype, np.uint8)
            self.assertEqual(task.start_map, (0, 0))
            self.assertEqual(task.goal_map, (156, 22))
            self.assertEqual(
                task.model_goal_row_column,
                (task.goal_model[1], task.goal_model[0]),
            )
            self.assertEqual(task.obstacle_grid[task.goal_model[1], task.goal_model[0]], 0)

    def test_one_cell_corridor_survives_both_model_sizes(self) -> None:
        cells = np.full((17, 257), LETHAL_OBSTACLE, dtype=np.uint8)
        cells[8, :] = 0
        costmap = Costmap2D(cells, 0.05)
        adapter = CostmapToUPathAdapter()
        for size in (64, 128):
            task = adapter.adapt(costmap, (0, 8), (256, 8), model_size=size)
            mapped_corridor = {
                task.transform.map_to_model(x, 8) for x in range(costmap.width)
            }
            self.assertGreater(len(mapped_corridor), 1)
            self.assertTrue(
                all(task.obstacle_grid[model_y, model_x] == 0 for model_x, model_y in mapped_corridor)
            )

    def test_vectorized_reduction_matches_cellwise_reference(self) -> None:
        rng = np.random.default_rng(20260930)
        values = np.array([0, 1, 127, 252, 253, 254, 255], dtype=np.uint8)
        policies = (
            CostmapPolicy(),
            CostmapPolicy(allow_unknown=True, collision_threshold=200),
            CostmapPolicy(additional_footprint_radius_m=0.11),
        )
        for height, width in ((1, 1), (5, 9), (23, 157), (180, 180)):
            cells = rng.choice(values, size=(height, width))
            costmap = Costmap2D(cells, 0.1)
            start, goal = (0, 0), (width - 1, height - 1)
            for policy in policies:
                collision = costmap.collision_mask(policy)
                for size in (64, 128):
                    with self.subTest(shape=cells.shape, policy=policy, size=size):
                        task = CostmapToUPathAdapter(policy).adapt(
                            costmap, start, goal, model_size=size
                        )
                        reference = np.ones((size, size), dtype=np.uint8)
                        transform = task.transform
                        for model_y in range(transform.offset_y, transform.offset_y + transform.content_height):
                            for model_x in range(transform.offset_x, transform.offset_x + transform.content_width):
                                x0, x1, y0, y1 = transform.model_to_map_bounds(model_x, model_y)
                                reference[model_y, model_x] = int(np.all(collision[y0:y1, x0:x1]))
                        for cell, model_cell in ((start, task.start_model), (goal, task.goal_model)):
                            if not collision[cell[1], cell[0]]:
                                reference[model_cell[1], model_cell[0]] = 0
                        np.testing.assert_array_equal(task.obstacle_grid, reference)
                        self.assertEqual(task.obstacle_grid.dtype, np.uint8)
                        self.assertFalse(task.obstacle_grid.flags.writeable)

    def test_adapt_world_uses_world_map_conversion(self) -> None:
        costmap = Costmap2D(np.zeros((20, 30), dtype=np.uint8), 0.2, -2.0, 4.0)
        start = (2, 3)
        goal = (28, 17)
        task = CostmapToUPathAdapter().adapt_world(
            costmap,
            costmap.map_to_world(*start),
            costmap.map_to_world(*goal),
            model_size=64,
        )
        self.assertEqual(task.start_map, start)
        self.assertEqual(task.goal_map, goal)


class AStarTests(unittest.TestCase):
    def test_fallback_can_be_disabled(self):
        def fail(grid, goal):
            raise TimeoutError("test inference timeout")
        costmap = Costmap2D(np.zeros((8, 8), dtype=np.uint8), 0.1)
        with self.assertRaises(TimeoutError):
            UPathAStar(enable_fallback=False).search(
                costmap, (0, 0), (7, 7), correction_factor_provider=fail)

    def assertSafePath(
        self,
        costmap: Costmap2D,
        result,
        policy: CostmapPolicy | None = None,
    ) -> None:
        self.assertTrue(result.found, result.reason)
        self.assertTrue(validate_path(costmap, result.path, policy), result.path)
        self.assertIsNotNone(result.metrics.path_cost)
        self.assertTrue(math.isfinite(result.metrics.path_cost))
        self.assertGreaterEqual(result.metrics.expansions, 1)
        self.assertTrue(math.isfinite(result.metrics.search_time_ms))
        self.assertTrue(math.isfinite(result.metrics.inference_time_ms))

    def test_empty_map(self) -> None:
        costmap = Costmap2D(np.zeros((30, 40), dtype=np.uint8), 0.1)
        result = UPathAStar().search(costmap, (1, 1), (38, 28))
        self.assertSafePath(costmap, result)
        self.assertEqual(result.metrics.heuristic_mode, "octile")
        self.assertEqual(result.metrics.inference_time_ms, 0.0)
        self.assertEqual(result.path[0], (1, 1))
        self.assertEqual(result.path[-1], (38, 28))

    def test_obstacle_with_gap(self) -> None:
        cells = np.zeros((40, 50), dtype=np.uint8)
        cells[:, 25] = LETHAL_OBSTACLE
        cells[20, 25] = 0
        costmap = Costmap2D(cells, 0.05)
        result = UPathAStar().search(costmap, (2, 2), (47, 37))
        self.assertSafePath(costmap, result)
        self.assertIn((25, 20), result.path)

    def test_narrow_corridor_uses_full_resolution_collision(self) -> None:
        cells = np.full((17, 257), LETHAL_OBSTACLE, dtype=np.uint8)
        cells[8, :] = 0
        costmap = Costmap2D(cells, 0.05)

        def optimistic_provider(grid: np.ndarray, goal: tuple[int, int]) -> np.ndarray:
            self.assertIn(grid.shape, ((64, 64), (128, 128)))
            return np.ones_like(grid, dtype=np.float32)

        result = UPathAStar().search(
            costmap,
            (0, 8),
            (256, 8),
            correction_factor_provider=optimistic_provider,
            model_size=64,
        )
        self.assertSafePath(costmap, result)
        self.assertTrue(all(y == 8 for _, y in result.path))

    def test_no_path(self) -> None:
        cells = np.zeros((20, 20), dtype=np.uint8)
        cells[:, 10] = LETHAL_OBSTACLE
        costmap = Costmap2D(cells, 0.1)
        result = UPathAStar().search(costmap, (2, 10), (17, 10))
        self.assertFalse(result.found)
        self.assertEqual(result.reason, "no_path")
        self.assertEqual(result.path, [])

    def test_start_equals_goal(self) -> None:
        costmap = Costmap2D(np.zeros((10, 10), dtype=np.uint8), 0.1)
        result = UPathAStar().search(costmap, (4, 7), (4, 7))
        self.assertTrue(result.found)
        self.assertEqual(result.path, [(4, 7)])
        self.assertEqual(result.metrics.path_cost, 0.0)

    def test_unknown_space_policy(self) -> None:
        cells = np.zeros((5, 9), dtype=np.uint8)
        cells[:, 4] = NO_INFORMATION
        costmap = Costmap2D(cells, 0.1)
        blocked = UPathAStar().search(costmap, (1, 2), (7, 2))
        self.assertFalse(blocked.found)
        self.assertEqual(blocked.reason, "no_path")
        allow_policy = CostmapPolicy(allow_unknown=True)
        allowed = UPathAStar(policy=allow_policy).search(costmap, (1, 2), (7, 2))
        self.assertSafePath(costmap, allowed, allow_policy)
        self.assertTrue(any(x == 4 for x, _ in allowed.path))

    def test_goal_outside_map(self) -> None:
        costmap = Costmap2D(np.zeros((10, 10), dtype=np.uint8), 0.1)
        result = UPathAStar().search(costmap, (1, 1), (10, 2))
        self.assertFalse(result.found)
        self.assertTrue(result.reason.startswith("invalid_goal:"))
        self.assertEqual(result.metrics.expansions, 0)

    def test_diagonal_corner_cutting_is_forbidden(self) -> None:
        cells = np.array([[0, LETHAL_OBSTACLE], [LETHAL_OBSTACLE, 0]], dtype=np.uint8)
        costmap = Costmap2D(cells, 0.1)
        result = UPathAStar().search(costmap, (0, 0), (1, 1))
        self.assertFalse(result.found)
        self.assertEqual(result.reason, "no_path")

    def test_cancellation_callback(self) -> None:
        costmap = Costmap2D(np.zeros((100, 100), dtype=np.uint8), 0.1)
        calls = 0

        def canceled() -> bool:
            nonlocal calls
            calls += 1
            return calls >= 5

        result = UPathAStar().search(
            costmap,
            (0, 0),
            (99, 99),
            cancellation_callback=canceled,
        )
        self.assertTrue(result.canceled)
        self.assertEqual(result.reason, "canceled")

    def test_model_failures_fallback_or_clamp_without_bypassing_collision(self) -> None:
        cells = np.zeros((35, 45), dtype=np.uint8)
        cells[:, 22] = LETHAL_OBSTACLE
        cells[17, 22] = 0
        costmap = Costmap2D(cells, 0.1)
        planner = UPathAStar(max_heuristic_multiplier=3.0)

        providers = (
            lambda grid, goal: (_ for _ in ()).throw(RuntimeError("inference failed")),
            lambda grid, goal: np.full(grid.shape, np.nan, dtype=np.float32),
            lambda grid, goal: np.full(grid.shape, np.inf, dtype=np.float32),
            lambda grid, goal: np.zeros(grid.shape, dtype=np.float32),
            lambda grid, goal: np.full(grid.shape, -1e30, dtype=np.float32),
        )
        for provider in providers:
            with self.subTest(provider=provider):
                result = planner.search(
                    costmap,
                    (2, 2),
                    (42, 32),
                    correction_factor_provider=provider,
                    model_size=64,
                )
                self.assertSafePath(costmap, result)
                self.assertIn((22, 17), result.path)
                self.assertTrue(
                    result.metrics.heuristic_mode == "octile_fallback"
                    or result.metrics.heuristic_clamps > 0
                )

    def test_partial_nan_uses_per_cell_fallback(self) -> None:
        costmap = Costmap2D(np.zeros((30, 30), dtype=np.uint8), 0.1)

        def partial(grid: np.ndarray, goal: tuple[int, int]) -> np.ndarray:
            output = np.full(grid.shape, np.nan, dtype=np.float32)
            output[goal] = 1.0
            return output

        result = UPathAStar().search(
            costmap,
            (1, 1),
            (28, 28),
            correction_factor_provider=partial,
            model_size=64,
        )
        self.assertSafePath(costmap, result)
        self.assertEqual(result.metrics.heuristic_mode, "upath_partial_fallback")
        self.assertGreater(result.metrics.heuristic_fallbacks, 0)

    def test_misleading_model_can_cost_expansions_but_path_stays_safe(self) -> None:
        cells = np.zeros((50, 70), dtype=np.uint8)
        cells[:, 35] = LETHAL_OBSTACLE
        cells[2, 35] = 0
        costmap = Costmap2D(cells, 0.1)
        planner = UPathAStar(max_heuristic_multiplier=4.0)
        baseline = planner.search(costmap, (2, 25), (67, 25))

        def misleading(grid: np.ndarray, goal: tuple[int, int]) -> np.ndarray:
            correction = np.ones(grid.shape, dtype=np.float32)
            correction[:, grid.shape[1] // 2 :] = 0.25
            return correction

        result = planner.search(
            costmap,
            (2, 25),
            (67, 25),
            correction_factor_provider=misleading,
            model_size=64,
        )
        self.assertSafePath(costmap, baseline)
        self.assertSafePath(costmap, result)
        self.assertGreater(result.metrics.expansions, baseline.metrics.expansions)
        self.assertIn((35, 2), result.path)

    def test_real_upath_inference_is_accepted_as_heuristic_only(self) -> None:
        costmap = Costmap2D(np.zeros((64, 64), dtype=np.uint8), 0.05)
        runtime = UPathInference(64, device="cpu", upath_root=UPATH_ROOT)
        result = UPathAStar().search(
            costmap,
            (2, 3),
            (60, 59),
            correction_factor_provider=runtime.predict,
            model_size=64,
        )
        self.assertSafePath(costmap, result)
        self.assertEqual(result.metrics.heuristic_mode, "upath")
        self.assertGreater(result.metrics.inference_time_ms, 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
