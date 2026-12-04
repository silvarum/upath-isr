import cv2
import numpy as np
from random import choice


maze_combinations = (
    (7, 0.07),
    (7, 0.08),
    (7, 0.09),
    (5, 0.10),
    (5, 0.11),
    (5, 0.12),
    (5, 0.13),
    (5, 0.14),
    # (16, 0.01),  # can be used for grids with len_side >= 256
    # (32, 0.004), # can be used for grids with len_side >= 512
)


def generate_dcaffo(len_side=512):
    """
    Generate a traversability map using the method
    from https://github.com/dcaffo98/path-planning-cnn
    """

    k, alpha = choice(maze_combinations)
    maze = np.random.rand(len_side, len_side)
    maze = np.where(maze > alpha, 1, 0)
    kernel = np.ones((k, k), np.uint8)
    maze = cv2.morphologyEx(maze.astype(np.uint8), cv2.MORPH_OPEN, kernel, iterations=1)

    return (1 - maze).astype(bool)
