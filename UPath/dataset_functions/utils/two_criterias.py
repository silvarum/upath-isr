import numpy as np
hardness_threshold = 1.05
SQRT2 = np.float32(1.41421356237)


def reachability_variety(T):
    C = T[..., 2]
    len_side = T.shape[1]
    scale = (len_side // 64) ** 2
    variety_threshold = 553 * scale   # np.sum(dijkstra_single_map(np.ones((11, 11)), (6, 6))) * scale
    return list(np.where(np.sum(C, axis=(1, 2), where=np.isfinite(C)) < variety_threshold)[0])


def octile_distance(p1, p2):
    x1, y1 = p1
    x2, y2 = p2
    dx = np.abs(x2 - x1)
    dy = np.abs(y2 - y1)
    return SQRT2 * np.minimum(dx, dy) + 1 * np.abs(dx - dy)


def find_digit_1(tensor):
    positions = [np.argwhere(tensor[k] == 1)[0] for k in range(tensor.shape[0])]
    return np.array(positions)


def reachability_hardness(T):
    B, C, D = T[..., 1], T[..., 2], T[..., 3]
    start = find_digit_1(D)
    end = find_digit_1(B)
    p1 = start[..., 0], start[..., 1]
    p2 = end[..., 0], end[..., 1]
    h = octile_distance(p1, p2)
    indices = []
    for i in range(C.shape[0]):
        if h[i] == 0 or (C[i, p1[0][i], p1[1][i]] / h[i]) < hardness_threshold:
            indices.append(i)
    return indices


def find_bad_gen_indices(T):
    """
    Applies two criteria to detect bad generations
    """
    bad_by_first_metric = reachability_variety(T)
    bad_by_second_metric = reachability_hardness(T)
    return np.asarray(sorted(set(bad_by_first_metric + bad_by_second_metric)), dtype=int)
