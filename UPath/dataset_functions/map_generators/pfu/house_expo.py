import os
import json
import random
import numpy as np
from pathlib import Path as OSPath
from matplotlib.path import Path as MathPath

THIS_FILE = OSPath(__file__).resolve()
PROJECT_ROOT = THIS_FILE.parent.parent.parent.parent
HOUSEEXPO_DIR = PROJECT_ROOT / "utils" / "json"


def json_to_square_matrix(json_data, len_side=64):
    border_pad = 25
    meter2pixel = 100
    verts = np.array(json_data["verts"]) * meter2pixel
    verts = verts.astype(int)

    if "bbox" in json_data:
        x_min = int(json_data["bbox"]["min"][0] * meter2pixel)
        y_min = int(json_data["bbox"]["min"][1] * meter2pixel)
        x_max = int(json_data["bbox"]["max"][0] * meter2pixel)
        y_max = int(json_data["bbox"]["max"][1] * meter2pixel)
    else:
        x_min, y_min = np.min(verts, axis=0)
        x_max, y_max = np.max(verts, axis=0)

    orig_width = x_max - x_min + border_pad * 2
    orig_height = y_max - y_min + border_pad * 2
    verts[:, 0] = verts[:, 0] - x_min + border_pad
    verts[:, 1] = verts[:, 1] - y_min + border_pad
    square_size = len_side

    scale = square_size / max(orig_width, orig_height)
    verts = (verts * scale).astype(int)

    scaled_width = int(orig_width * scale)
    scaled_height = int(orig_height * scale)
    offset_x = (square_size - scaled_width) // 2
    offset_y = (square_size - scaled_height) // 2
    verts[:, 0] += offset_x
    verts[:, 1] += offset_y

    matrix = np.ones((square_size, square_size), dtype=np.uint8)
    for i in range(len(verts)):
        x1, y1 = verts[i]
        x2, y2 = verts[(i + 1) % len(verts)]
        if (0 <= x1 < square_size and 0 <= y1 < square_size and
            0 <= x2 < square_size and 0 <= y2 < square_size):
            draw_line(matrix, x1, y1, x2, y2)

    polygon_path = MathPath(verts)
    y_len_side, x_len_side = np.mgrid[:square_size, :square_size]
    points = np.column_stack((x_len_side.ravel(), y_len_side.ravel()))

    mask = polygon_path.contains_points(points).reshape(square_size, square_size)

    inside_matrix = np.ones((square_size, square_size), dtype=np.uint8)
    inside_matrix[~mask] = 0
    inside_matrix[matrix == 0] = 0

    return inside_matrix


# Bresenham's line algorithm
def draw_line(matrix, x0, y0, x1, y1):
    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy

    while True:
        if 0 <= y0 < matrix.shape[0] and 0 <= x0 < matrix.shape[1]:
            matrix[y0, x0] = 0

        if x0 == x1 and y0 == y1:
            break

        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x0 += sx
        if e2 < dx:
            err += dx
            y0 += sy


def process_single_random_json(len_side=64):
    json_dir = HOUSEEXPO_DIR
    all_json_files = [f for f in os.listdir(json_dir) if f.endswith('.json')]
    total_files = len(all_json_files)

    if total_files == 0:
        raise FileNotFoundError(f"There are no JSON files in {json_dir}")

    random_file = random.choice(all_json_files)
    map_id = os.path.splitext(random_file)[0]  # Удаляем расширение .json
    json_path = os.path.join(json_dir, random_file)
    with open(json_path, 'r') as f:
        json_data = json.load(f)

    return json_to_square_matrix(json_data, len_side), map_id

def generate_house_expo(len_side=64):
    """
    Generates a downsampled version of a randomly
    selected room from the HouseExpo dataset.

    The room whose hex ID is 17d28c7ece8ec16fd287295dd95aca85
    becomes completely non-traversable after downsampling, so it is excluded.
    """

    A, map_id = process_single_random_json(len_side=len_side)
    while (map_id == "17d28c7ece8ec16fd287295dd95aca85"): # len(ones_indices) == 0
         A, map_id = process_single_random_json(len_side=len_side)
    return A
