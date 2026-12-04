import random
import numpy as np

def generate_maze(len_side=64):
    """
    Generate a maze using Prim’s algorithm
    """

    grid = np.ones((len_side, len_side), dtype=int)
    start = (0, 0)
    stack = [start]
    grid[0, 0] = 0

    directions = [(-2, 0), (2, 0), (0, -2), (0, 2)]

    def neighbors(cell):
        x, y = cell
        result = []
        for dx, dy in directions:
            nx, ny = x + dx, y + dy
            if 0 <= nx < len_side and 0 <= ny < len_side:
                result.append((nx, ny))
        return result

    visited = np.zeros((len_side, len_side), dtype=bool)
    visited[0, 0] = True

    while stack:
        current = stack[-1]
        unvisited = [n for n in neighbors(current) if not visited[n[0], n[1]]]
        if unvisited:
            next_cell = random.choice(unvisited)
            mid = ((current[0] + next_cell[0]) // 2, (current[1] + next_cell[1]) // 2)
            grid[next_cell[0], next_cell[1]] = 0
            grid[mid[0], mid[1]] = 0
            visited[next_cell[0], next_cell[1]] = True
            stack.append(next_cell)
        else:
            stack.pop()

    return (1 - grid).astype(bool)
