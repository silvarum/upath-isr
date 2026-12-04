import random
import numpy as np

def generate_Perlin(len_side=64):
    grid = [[random.randint(0, 1) for _ in range(len_side)] for _ in range(len_side)]
    for _ in range(2):
        new_grid = [[0 for _ in range(len_side)] for _ in range(len_side)]
        for i in range(len_side):
            for j in range(len_side):
                neighbors = [
                    grid[x][y] for x in range(max(0, i - 1), min(len_side, i + 2))
                               for y in range(max(0, j - 1), min(len_side, j + 2))
                ]
                new_grid[i][j] = 1 if sum(neighbors) > 4 else 0
        grid = new_grid

    return (1 - np.array(grid)).astype(bool)
