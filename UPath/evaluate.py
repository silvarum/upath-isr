"""Evaluate A*, Weighted A*, and UPath on UPF tasks at one resolution."""

import argparse
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from tqdm import trange

from planners.astar import Map, SearchTreePQD, astar, global_octile_distance, make_path
from planners.model import UPathModel


ROOT = Path(__file__).resolve().parent


def read_tasks(directory, size, limit):
    maps, starts, goals = (
        np.load(directory / f"{name}.npy", mmap_mode="r")[:limit]
        for name in ("maps", "starts", "goals")
    )
    if not len(maps) or maps.shape[1:] != (1, size, size):
        raise ValueError(f"Expected nonempty arrays of shape (N, 1, {size}, {size})")
    for endpoints in (starts, goals):
        if endpoints.shape != maps.shape or not np.all(np.count_nonzero(endpoints, axis=(1, 2, 3)) == 1):
            raise ValueError("Each task needs one start and one goal")
    return maps, starts, goals


def search(cells, start, goal, weight, factors=None):
    begin = perf_counter()
    grid = Map(cells)
    if start == goal or not grid.traversable(*start) or not grid.traversable(*goal):
        raise ValueError(f"Invalid start/goal pair: {start}, {goal}")
    heuristic = global_octile_distance(*cells.shape, *goal)
    if factors is not None:
        multiplier = 1.0 + np.count_nonzero(cells == 0) / cells.size if weight is None else weight
        heuristic = multiplier * heuristic / np.maximum(factors, 1e-9)
    elif weight != 1.0:
        heuristic = weight * heuristic
    result = astar(grid, *start, *goal, heuristic, SearchTreePQD)
    if not result[0]:
        raise ValueError(f"No path between {start} and {goal}")
    path, cost = make_path(result[1])
    expansions = len(result[-1])
    del result, path
    return cost, expansions, perf_counter() - begin


def evaluate(args):
    size = args.size
    maps, starts, goals = read_tasks(args.dataset or ROOT / f"datasets/{size}/upf/test", size, args.limit)
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(1)
    model = UPathModel(resolution=(size, size), skip=not args.no_skip, downsample_steps={64: 3, 128: 4}[size])
    checkpoint = args.checkpoint or ROOT / f"weights/UPath_{size}x{size}"
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.to(device).eval()

    def predict(inputs):
        with torch.inference_mode():
            return (model(inputs) + 1) / 2

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    records = {"A*": [], **{f"WA* ({weight:g})": [] for weight in args.weights}, "UPath": []}
    first = torch.from_numpy(np.concatenate((maps[:1], goals[:1]), axis=1).astype(np.float32)).to(device)
    predict(first)
    synchronize()
    inference_time = 0.0
    for offset in trange(0, len(maps), args.batch_size, desc="UPF batches", disable=None):
        batch = slice(offset, offset + args.batch_size)
        inputs = torch.from_numpy(np.concatenate((maps[batch], goals[batch]), axis=1).astype(np.float32))
        begin = perf_counter()
        predictions = predict(inputs.to(device)).cpu().numpy()
        synchronize()
        inference_time += perf_counter() - begin
        for cells, start_mask, goal_mask, factors in zip(maps[batch], starts[batch], goals[batch], predictions):
            start = tuple(np.argwhere(start_mask[0])[0])
            goal = tuple(np.argwhere(goal_mask[0])[0])
            records["A*"].append(search(cells[0], start, goal, 1.0))
            for weight in args.weights:
                records[f"WA* ({weight:g})"].append(search(cells[0], start, goal, weight))
            records["UPath"].append(search(cells[0], start, goal, args.multiplier, factors[0]))

    measurements = {name: np.asarray(rows) for name, rows in records.items()}
    baseline = measurements["A*"][:, :2]
    print(f"{len(maps)} tasks, {size}x{size}, {device}, batch size {args.batch_size}")
    print(f"{'Method':<14} {'Optimal (%)':>12} {'Cost (%)':>18} {'Expansions (%)':>18} {'Search (s)':>12}")
    for name, rows in measurements.items():
        ratios = rows[:, :2] / baseline
        cost, expansions = 100 * ratios.T
        optimal = 100 * np.isclose(ratios[:, 0], 1, rtol=1e-5, atol=1e-8).mean()
        print(f"{name:<14} {optimal:12.2f} {cost.mean():9.2f} ± {cost.std():5.2f}"
              f" {expansions.mean():9.2f} ± {expansions.std():5.2f} {rows[:, 2].sum():12.3f}")
    print(f"UPath inference and transfers: {inference_time:.3f} s")
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(args.output, inference_seconds=inference_time, **measurements)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, required=True, choices=(64, 128))
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--weights", type=float, nargs="*", default=[2, 5, 100])
    parser.add_argument("--multiplier", type=float, help="Override the map-dependent UPath multiplier")
    parser.add_argument("--no-skip", action="store_true", help="Load an ablation checkpoint without skip connections")
    parser.add_argument("--limit", type=int, help="Evaluate only the first N tasks")
    parser.add_argument("--output", type=Path, help="Save per-task cost, expansions and search time as an NPZ")
    args = parser.parse_args()
    if args.batch_size <= 0 or (args.limit is not None and args.limit <= 0):
        parser.error("--batch-size and --limit must be positive")
    if any(not math.isfinite(weight) or weight < 1 for weight in args.weights):
        parser.error("--weights must be finite and at least 1")
    if args.multiplier is not None and (not math.isfinite(args.multiplier) or args.multiplier <= 0):
        parser.error("--multiplier must be finite and positive")
    args.weights = list(dict.fromkeys(args.weights))
    evaluate(args)
