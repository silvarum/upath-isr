import numpy as np
import heapq
from numba import njit

SQRT2 = np.float32(1.41421356237)

@njit
def dijkstra_single_map(walk, start):
    start_row, start_col = start[0], start[1]
    rows, cols = walk.shape
    inf = np.float32(np.inf)
    dist = np.full(walk.shape, inf, dtype=np.float32)
    dist[start_row, start_col] = np.float32(0.)

    pq = [(np.float32(0.), start_row, start_col)]
    dirs = (( 1,  0, np.float32(1.)),
            (-1,  0, np.float32(1.)),
            ( 0,  1, np.float32(1.)),
            ( 0, -1, np.float32(1.)),
            (-1, -1, SQRT2),
            (-1,  1, SQRT2),
            ( 1, -1, SQRT2),
            ( 1,  1, SQRT2))

    while pq:
        cur_d, r, c = heapq.heappop(pq)
        if cur_d > dist[r, c]:
            continue
        for dr, dc, w in dirs:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < rows and 0 <= nc < cols):
                continue
            if walk[nr, nc] == 0:
                continue
            nd = cur_d + w
            if nd < dist[nr, nc]:
                dist[nr, nc] = nd
                heapq.heappush(pq, (nd, nr, nc))
    return dist
