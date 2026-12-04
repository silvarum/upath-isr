"""Select original start/goal tasks with detours and TurtleBot clearance."""
import hashlib
import heapq
import json
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt


def shortest_path(free, start, goal):
    height, width = free.shape
    if not free[start] or not free[goal]: return None
    queue = [(0., 0., start)]
    costs, parents = {start: 0.}, {}
    while queue:
        _, cost, cell = heapq.heappop(queue)
        if cost != costs[cell]: continue
        if cell == goal:
            path = [cell]
            while cell in parents:
                cell = parents[cell]; path.append(cell)
            return list(reversed(path)), cost
        row, col = cell
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            nr, nc = row+dr, col+dc
            if not (0 <= nr < height and 0 <= nc < width and free[nr, nc]): continue
            if dr and dc and not (free[row+dr, col] and free[row, col+dc]): continue
            neighbor = (nr, nc)
            new_cost = cost+math.hypot(dr, dc)
            if new_cost >= costs.get(neighbor, math.inf): continue
            costs[neighbor], parents[neighbor] = new_cost, cell
            heapq.heappush(queue, (new_cost+math.dist(neighbor, goal), new_cost, neighbor))
    return None


def select():
    root = Path(__file__).resolve().parents[2]
    dataset = root/'UPath/datasets/64/upf/test'
    out = root/'ros_experiment/artifacts/upf64_tasks'
    out.mkdir(exist_ok=True, parents=True)
    maps = np.load(dataset/'maps.npy', mmap_mode='r')
    starts = np.load(dataset/'starts.npy', mmap_mode='r')
    goals = np.load(dataset/'goals.npy', mmap_mode='r')
    tasks, shortlist = {}, {}
    for category, begin, end, seed in (('city', 10000, 12000, 6105), ('indoor', 12000, 14000, 6106)):
        candidates = []
        # These blocks were visually audited: building/street layouts, then
        # indoor floorplans. The downloaded archive has no category labels;
        # its order differs from the current generator's Python import order.
        for index in range(begin, end, 5):
            occupied = maps[index, 0]
            start, goal = tuple(np.argwhere(starts[index, 0])[0]), tuple(np.argwhere(goals[index, 0])[0])
            distance = math.dist(start, goal)
            if not 15 <= distance <= 50: continue
            clearance = distance_transform_edt(np.pad(~occupied, 1))[1:-1, 1:-1]
            for scale in (.25, .30, .40):
                # Conservative distance to a cell's occupied square, not just
                # to its center, including the outside of the source grid.
                safe = clearance >= (.32/scale+math.sqrt(.5))
                result = shortest_path(safe, start, goal)
                if result is None: continue
                path, length = result
                ratio = length/distance
                if not 7 <= length*scale <= 21 or ratio < 1.25: continue
                min_clearance = min(clearance[r, c] for r, c in path)
                changes = sum((a[0]-b[0], a[1]-b[1]) != (b[0]-c[0], b[1]-c[1])
                              for a, b, c in zip(path, path[1:], path[2:]))
                # Prefer substantial, nontrivial detours, yet keep recordings
                # short enough to inspect. No planner results enter selection.
                score = min(ratio, 2.5)*4 + min(length, 65)/65 + min(changes, 15)/15 - scale
                candidates.append((score, index, scale, path, length, ratio, min_clearance))
                break
        if not candidates: raise RuntimeError(f'No suitable {category} task')
        candidates.sort(reverse=True)
        shortlist[category] = [{'index': c[1], 'scale': c[2], 'path_m': c[4]*c[2], 'ratio': c[5]}
                               for c in candidates[:12]]
        _, index, scale, path, length, ratio, clearance = candidates[0]
        occupied = maps[index, 0]
        start = np.argwhere(starts[index, 0])[0].tolist()
        goal = np.argwhere(goals[index, 0])[0].tolist()
        name = 'upf_'+category
        np.savez_compressed(out/(name+'.npz'), occupied=occupied,
                            start_mask=starts[index, 0], goal_mask=goals[index, 0],
                            reference_path_rc=np.asarray(path))
        tasks[name] = {'dataset': 'UPF 64x64 test', 'category': category, 'index': index,
                       'sample_file': name+'.npz', 'start_rc': start, 'goal_rc': goal,
                       'occupied_sha256': hashlib.sha256(occupied.tobytes()).hexdigest(),
                       'cell_size_m': scale, 'seed': seed,
                       'reference_clearance_path_m': length*scale,
                       'reference_detour_ratio': ratio,
                       'conservative_reference_clearance_m': (clearance-math.sqrt(.5))*scale}
    selection = {'dataset_directory': str(dataset), 'index_convention': 'zero-based',
                 'category_identification': 'Visual audit of the downloaded map blocks; archive has no labels',
                 'criteria': 'Original endpoints, robot-clearance path, substantial obstacle detour; no planner outcomes used',
                 'tasks': tasks, 'shortlist': shortlist}
    (out/'selection.json').write_text(json.dumps(selection, indent=2))
    print(json.dumps(tasks, indent=2))


if __name__ == '__main__':
    select()
