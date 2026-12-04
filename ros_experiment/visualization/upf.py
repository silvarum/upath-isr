"""Convert selected UPF binary grids to exact unions of Gazebo boxes."""
import hashlib
import json
import math
import os
from pathlib import Path
import runpy

import numpy as np
import yaml


def obstacle_rectangles(grid, cell_size):
    """Merge identical occupied row intervals; preserve every occupied cell."""
    height, width = grid.shape
    active, rectangles = {}, []
    for row in range(height+1):
        intervals = []
        if row < height:
            edges = np.diff(np.pad(grid[row].astype(np.int8), (1, 1)))
            intervals = list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))
        current = set(intervals)
        for (left, right), top in list(active.items()):
            if (left, right) not in current:
                rectangles.append(((left+right-width)*cell_size/2,
                                   (height-top-row)*cell_size/2,
                                   (right-left)*cell_size, (row-top)*cell_size))
                del active[left, right]
        for interval in intervals:
            active.setdefault(interval, row)
    return rectangles


def world_cell(cell, shape, scale):
    row, col = cell
    return ((col+.5-shape[1]/2)*scale, (shape[0]/2-row-.5)*scale)


def prepare_task(root, out, scenario, planner_id):
    selection_root = root/'visualization/tasks'
    task = json.loads((selection_root/'selection.json').read_text())['tasks'][scenario]
    with np.load(selection_root/task['sample_file']) as arrays:
        sample = dict(arrays)
    occupied = sample['occupied'].astype(bool)
    if hashlib.sha256(occupied.tobytes()).hexdigest() != task['occupied_sha256']:
        raise ValueError(f'UPF grid checksum mismatch: {scenario}')
    scale = task['cell_size_m']
    rects = obstacle_rectangles(occupied, scale)
    span_x, span_y = occupied.shape[1]*scale, occupied.shape[0]*scale
    # A fence outside the dataset grid keeps the physical robot inside it;
    # no source-grid cell is changed by this fence.
    rects += [(0, -span_y/2-.05, span_x+.2, .1), (0, span_y/2+.05, span_x+.2, .1),
              (-span_x/2-.05, 0, .1, span_y), (span_x/2+.05, 0, .1, span_y)]
    os.environ['BASELINE_OUTPUT'] = str(out)
    os.environ['BASELINE_RECTS'] = json.dumps(rects)
    runpy.run_path(str(root/'baseline/generate_world.py'))
    world = out/'world.sdf'
    world.write_text(world.read_text().replace('<gravity>',
        '<plugin filename="gz-sim-scene-broadcaster-system" '
        'name="gz::sim::systems::SceneBroadcaster"/><gravity>'))
    start_xy = world_cell(task['start_rc'], occupied.shape, scale)
    goal_xy = world_cell(task['goal_rc'], occupied.shape, scale)
    path = sample['reference_path_rc']
    next_xy = world_cell(path[min(3, len(path)-1)], occupied.shape, scale)
    previous_xy = world_cell(path[max(0, len(path)-4)], occupied.shape, scale)
    start = [*start_xy, math.atan2(next_xy[1]-start_xy[1], next_xy[0]-start_xy[0])]
    goal = [*goal_xy, math.atan2(goal_xy[1]-previous_xy[1], goal_xy[0]-previous_xy[0])]
    spec = {'scenario': scenario, 'planner': planner_id, 'seed': task['seed'],
            'start': start, 'goal': goal, 'rects': rects, 'robot_collision_radius_m': .25,
            'source_dataset': task, 'view_span_m': max(span_x, span_y),
            'ground_truth_position_tolerance_m': .5}
    (out/'scenario.json').write_text(json.dumps(spec, indent=2))
    mission = {k: dict(zip(('x', 'y', 'yaw'), spec[k])) for k in ('start', 'goal')}
    mission.update(frame_id='map', position_tolerance_m=.30, yaw_tolerance_rad=.30)
    (out/'goal.json').write_text(json.dumps(mission, indent=2))
    resolution = .05
    ratio = round(scale/resolution)
    if abs(ratio*resolution-scale) > 1e-9:
        raise ValueError('Physical cell size must be a multiple of 0.05 m')
    reference = np.repeat(np.repeat(occupied, ratio, axis=0), ratio, axis=1)
    pixels = np.where(reference, 0, 254).astype(np.uint8)
    (out/'map.pgm').write_bytes(f'P5\n{pixels.shape[1]} {pixels.shape[0]}\n255\n'.encode()+pixels.tobytes())
    (out/'map.yaml').write_text(yaml.safe_dump({
        'image': 'map.pgm', 'mode': 'trinary', 'resolution': resolution,
        'origin': [-span_x/2, -span_y/2, 0.], 'negate': 0,
        'occupied_thresh': .65, 'free_thresh': .25}))
    (out/'mapping_config.json').write_text(json.dumps({
        'width': pixels.shape[1], 'height': pixels.shape[0],
        'resolution': resolution, 'origin': [-span_x/2, -span_y/2]}))
    np.savez_compressed(out/'source_task.npz', **sample)
    return spec
