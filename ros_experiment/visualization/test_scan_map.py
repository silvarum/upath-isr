import unittest
import numpy as np
from scan_map import ScanMap


class ScanMapTests(unittest.TestCase):
    def test_hit_leaves_cells_behind_wall_unknown(self):
        m = ScanMap(20, 10, .1, (0., 0.))
        self.assertTrue(np.all(m.data == -1))
        m.integrate([.8], 0., 1., .1, 2., (.2, .55, 0.))
        grid = m.data.reshape(10, 20)
        self.assertEqual(grid[5, 10], 100)
        self.assertEqual(grid[5, 4], 0)
        self.assertTrue(np.all(grid[5, 11:] == -1))
        self.assertTrue(np.all(grid[0] == -1))

    def test_infinite_return_clears_space_without_inventing_obstacle(self):
        m = ScanMap(20, 10, .1, (0., 0.))
        m.integrate([float('inf')], 0., 1., .1, 2., (.2, .55, 0.))
        self.assertFalse(np.any(m.data == 100))
        self.assertGreater(np.count_nonzero(m.data == 0), 10)

    def test_new_ray_clears_old_obstacle(self):
        m = ScanMap(20, 10, .1, (0., 0.))
        m.integrate([.8], 0., 1., .1, 2., (.2, .55, 0.))
        for _ in range(4):
            m.integrate([1.2], 0., 1., .1, 2., (.2, .55, 0.))
        self.assertEqual(m.data.reshape(10, 20)[5, 10], 0)


if __name__ == '__main__':
    unittest.main()
