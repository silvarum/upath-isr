import numpy as np

STEP = 2

def generate_pyramid(len_side: int = 64) -> np.ndarray:
    grid   = np.zeros((len_side, len_side), dtype=int)
    top, bottom = 0, len_side - 1
    left, right = 0, len_side - 1
    direction   = 0

    while top <= bottom and left <= right:
        if direction == 0:
            grid[top, left:right + 1] = 1
            top += STEP
        elif direction == 1:
            grid[top:bottom + 1, right] = 1
            right -= STEP
        elif direction == 2:
            grid[bottom, right:left - 1:-1] = 1
            bottom -= STEP
        else:
            grid[bottom:top - 1:-1, left] = 1
            left += STEP
        direction = (direction + 1) % 4

    return 1 - grid


def generate_mask(len_side: int = 64) -> np.ndarray:
    half      = len_side // 2
    segment_n = (half - 2) // 2

    arr1 = np.array([[i, i - 1]                 for i in range(half - 2, 0, -2)])
    arr2 = np.array([[i + 1, i]                 for i in range(half, len_side - 2, 2)])[::-1]
    arr3 = np.array([[i + 1, len_side - 1 - i]  for i in range(2, half, 2)])
    arr4 = np.array([[len_side - 2 - i, i]      for i in range(0, half - 2, 2)])

    arr  = np.stack([arr1, arr2, arr3, arr4], axis=1)  # shape: (segment_n, 4, 2)

    remove_counts  = np.random.choice([1, 2, 3], size=segment_n, p=[0.25, 0.5, 0.25])
    random_indices = np.argsort(np.random.rand(segment_n, 4), axis=1)
    mask           = random_indices >= remove_counts[:, None]
    arr[mask]      = 0

    valid_rows = (arr != 0).any(axis=2)
    indices_to_zero = arr[valid_rows]
    return indices_to_zero.astype(int)


def generate_masked_pyramid(len_side: int = 64) -> np.ndarray:
    pyramid = generate_pyramid(len_side)
    mask    = generate_mask(len_side)
    pyramid[mask[:, 0], mask[:, 1]] = 0
    return pyramid.astype(bool)
