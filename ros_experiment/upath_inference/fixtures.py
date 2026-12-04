"""Deterministic synthetic inputs; these are interface fixtures, not evaluation data."""

from __future__ import annotations

import numpy as np


def fixed_examples(size: int) -> list[tuple[str, np.ndarray, tuple[int, int]]]:
    empty = np.zeros((size, size), dtype=np.uint8)

    structured = np.zeros((size, size), dtype=np.uint8)
    structured[size // 4 : 3 * size // 4, size // 3] = 1
    structured[size // 2, size // 3 : 5 * size // 6] = 1
    structured[size // 2, size // 2] = 0

    generator = np.random.default_rng(20260918 + size)
    random_grid = (generator.random((size, size)) < 0.22).astype(np.uint8)
    random_goal = (size // 3, 2 * size // 3)
    random_grid[random_goal] = 0

    return [
        ("empty", empty, (size - 2, size - 3)),
        ("structured", structured, (size // 2, size // 2)),
        ("seeded_random", random_grid, random_goal),
    ]


def benchmark_example(size: int) -> tuple[np.ndarray, tuple[int, int]]:
    _, grid, goal = fixed_examples(size)[-1]
    return grid, goal
