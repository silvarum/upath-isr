import numpy as np

def generate_rotational_symmetry(len_side=64):
    """Generates discrete uniform noise in one corner quadrant and symmetrize it across the other three quadrants"""
    half = len_side // 2
    quadrant = np.random.choice([0, 1], (half, half))
    grid = np.ones((len_side, len_side), dtype=bool)

    grid[:half, :half] = quadrant
    grid[:half, half:] = np.fliplr(quadrant)
    grid[half:, :half] = np.flipud(quadrant)
    grid[half:, half:] = np.flipud(np.fliplr(quadrant))

    return grid
