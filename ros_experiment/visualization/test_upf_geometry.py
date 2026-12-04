import unittest

import numpy as np

from upf import obstacle_rectangles, world_cell


class UPFGeometryTests(unittest.TestCase):
    def test_boxes_cover_exactly_the_source_occupied_cells(self):
        rng = np.random.default_rng(5)
        for shape in ((8, 12), (64, 64)):
            grid = rng.random(shape) < .4
            rectangles = obstacle_rectangles(grid, .25)
            for row, col in np.ndindex(shape):
                x, y = world_cell((row, col), shape, .25)
                covers = sum(abs(x-cx) < w/2 and abs(y-cy) < h/2
                             for cx, cy, w, h in rectangles)
                self.assertEqual(covers, int(grid[row, col]))

    def test_image_north_and_world_north_match(self):
        self.assertEqual(world_cell((0, 0), (4, 4), 1.), (-1.5, 1.5))
        self.assertEqual(world_cell((3, 3), (4, 4), 1.), (1.5, -1.5))


if __name__ == '__main__':
    unittest.main()
