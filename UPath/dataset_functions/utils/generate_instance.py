import numpy as np
from tqdm import tqdm
from utils.backwards_dijkstra import dijkstra_single_map
from numba import njit, prange


def mark_goal(traversability_map):
    goal = np.zeros_like(traversability_map, dtype=bool)
    for i in range(traversability_map.shape[0]):
        ones_indices = np.argwhere(traversability_map[i] == 1)
        j, k = ones_indices[np.random.choice(len(ones_indices))]
        goal[i, j, k] = 1
    return goal


@njit(parallel=True)
def calculate_optimal_heuristic(traversability_map, goal):
    N, rows, cols = traversability_map.shape
    optimal_heuristic = np.full((N, rows, cols), np.inf, dtype=np.float32)

    for i in prange(N):
        for j in range(rows):
            for k in range(cols):
                if goal[i, j, k] == 1:
                    start = (j, k)
                    break
            else:
                continue
            break

        optimal_heuristic[i] = dijkstra_single_map(traversability_map[i], start)

    return optimal_heuristic


def mark_start(optimal_heuristic):
    N, rows, cols = optimal_heuristic.shape
    start = np.zeros((N, rows, cols), dtype=bool)
    for i in tqdm(range(N), desc="Mark start"):
        valid_distances = optimal_heuristic[i][optimal_heuristic[i] != np.inf]
        threshold = np.percentile(valid_distances, 70)
        top_indices = np.argwhere((optimal_heuristic[i] >= threshold) & (optimal_heuristic[i] != np.inf))
        if len(top_indices) > 0:
            random_idx = np.random.choice(len(top_indices))
            j, k = top_indices[random_idx]
            start[i, j, k] = 1
    return start


def calculate_optimal_correction_factor(goals, optimal_heuristic):
    def octile_distance_vectorized(i_coords, j_coords, goal_i, goal_j):
        dx = np.abs(i_coords - goal_i)
        dy = np.abs(j_coords - goal_j)
        return np.maximum(dx, dy) + (np.sqrt(2) - 1) * np.minimum(dx, dy)

    cf = np.zeros_like(goals).astype(float)
    N, rows, cols = optimal_heuristic.shape
    i_coords, j_coords = np.indices((rows, cols))

    for idx in tqdm(range(N), desc="Calculate cf"):
        goal_i, goal_j = np.where(goals[idx])
        goal_i, goal_j = goal_i[0], goal_j[0]
        cf[idx, goal_i, goal_j] = 1.0
        distances = octile_distance_vectorized(i_coords, j_coords, goal_i, goal_j)
        mask = optimal_heuristic[idx] > 0
        cf[idx, mask] = distances[mask] / optimal_heuristic[idx, mask]

    return cf

def generate_instance(A):
    B = mark_goal(A)
    C = calculate_optimal_heuristic(A, B)
    D = mark_start(C)
    C[C == np.inf] = 0
    E = calculate_optimal_correction_factor(B, C)
    return np.stack([A, B, C, D, E], axis=-1)
