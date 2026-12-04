"""Generate fresh Beta training splits or UPF-style evaluation tasks."""

import argparse
from pathlib import Path
import random
from tempfile import TemporaryDirectory

import numpy as np
from tqdm import tqdm

from map_generators.figures import figures
from map_generators.pfu import pfu
from utils.generate_instance import generate_instance
from utils.two_criterias import find_bad_gen_indices


DATASETS = Path(__file__).resolve().parents[1] / "datasets"
GENERATORS = {**figures, "upf": pfu}


def valid_instances(generator, count, size):
    parts = []
    remaining = count
    for _ in range(30):
        maps = []
        while len(maps) < remaining:
            candidate = generator(size)
            if np.count_nonzero(candidate) > 1:
                maps.append(candidate)
        tasks = generate_instance(np.asarray(maps))
        accepted = np.ones(remaining, dtype=bool)
        accepted[find_bad_gen_indices(tasks)] = False
        parts.append(tasks[accepted])
        remaining -= np.count_nonzero(accepted)
        if remaining == 0:
            return np.concatenate(parts)
    raise RuntimeError(f"Could not generate {count} valid tasks using {generator.__name__}")


def generate_dataset(name, count, size, split, seed, chunk_size):
    generators = GENERATORS[name]
    if callable(generators):
        generators = {name: generators}
    if count <= 0 or count % len(generators):
        raise ValueError(f"Count must be positive and divisible by {len(generators)}")

    random.seed(seed)
    np.random.seed(seed)
    output = DATASETS / str(size) / name / split
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="generation-", dir=output.parent) as temp:
        staging = Path(temp) / split
        staging.mkdir()
        write_arrays(staging, count, size, generators, chunk_size)
        staging.rename(output)
    print(output)


def write_arrays(output, count, size, generators, chunk_size):
    arrays = {
        file: np.lib.format.open_memmap(
            output / f"{file}.npy", mode="w+", dtype=dtype, shape=(count, 1, size, size)
        )
        for file, dtype in (("maps", bool), ("starts", bool), ("goals", bool), ("cf", np.float32))
    }
    per_family = count // len(generators)
    offset = 0
    for family, generator in generators.items():
        for start in tqdm(range(0, per_family, chunk_size), desc=family):
            batch_size = min(chunk_size, per_family - start)
            tasks = valid_instances(generator, batch_size, size)
            rows = slice(offset, offset + batch_size)
            arrays["maps"][rows, 0] = ~tasks[..., 0].astype(bool)
            arrays["goals"][rows, 0] = tasks[..., 1]
            arrays["starts"][rows, 0] = tasks[..., 3]
            arrays["cf"][rows, 0] = tasks[..., 4]
            offset += batch_size
    for array in arrays.values():
        array.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=GENERATORS, default="beta_figures")
    parser.add_argument("--size", type=int, choices=(64, 128), default=64)
    parser.add_argument("--split", choices=("train", "val", "test"), default="train")
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--chunk-size", type=int, default=128)
    args = parser.parse_args()
    if args.chunk_size <= 0:
        parser.error("--chunk-size must be positive")
    generate_dataset(args.dataset, args.count, args.size, args.split, args.seed, args.chunk_size)
