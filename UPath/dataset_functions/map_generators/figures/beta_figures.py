import numpy as np
from .beta import generate_beta
import math
import matplotlib.pyplot as plt
from matplotlib.path import Path


def generate_centers(n, len_side=64):
    centers = np.random.uniform(0, len_side, size=(n, 2))
    return centers


def assign_figure_types(n, type_ratios):
    types = np.array(list(type_ratios.keys()))
    weights = np.array(list(type_ratios.values()), dtype=float)
    probabilities = weights / weights.sum()
    assigned_types = np.random.choice(types, size=n, p=probabilities)
    return assigned_types


def sample_area(S_remaining, remaining_count, gamma_shape=5):
    m = S_remaining / remaining_count
    scale = m / gamma_shape  # m = gamma_shape * scale
    area = np.random.gamma(gamma_shape, scale)
    while area > S_remaining:
        area = np.random.gamma(gamma_shape, scale)
    return area


def sample_map(total_area, n_figures, type_ratios, figure_generator, len_side=64):
    centers = generate_centers(n_figures, len_side)
    assigned_types = assign_figure_types(n_figures, type_ratios)
    figures = []
    S_remaining = total_area

    for i in range(n_figures):
        remaining_count = n_figures - i
        if remaining_count > 1:
            area = sample_area(S_remaining, remaining_count)
        else:
            area = S_remaining
        fig_type = assigned_types[i]
        center = tuple(centers[i])
        figure = figure_generator(fig_type, center, area)
        figures.append(figure)
        S_remaining -= area
    return figures


def square_generator(fig_type, center, area):
    side = math.sqrt(area)
    half_side = side / 2
    x, y = center
    vertices = [
        (x - half_side, y - half_side),
        (x + half_side, y - half_side),
        (x + half_side, y + half_side),
        (x - half_side, y + half_side)
    ]
    return {"type": fig_type, "center": center, "area": area, "vertices": vertices}


def circle_generator(fig_type, center, area):
    radius = math.sqrt(area / math.pi)
    return {"type": fig_type, "center": center, "area": area, "radius": radius}


def cross_generator(fig_type, center, area):
    t = 2
    a = (area + 4) / 8.0
    half_t = t / 2.0
    cx, cy = center
    vertices = [
        (cx - a, cy - half_t),
        (cx - half_t, cy - half_t),
        (cx - half_t, cy - a),
        (cx + half_t, cy - a),
        (cx + half_t, cy - half_t),
        (cx + a, cy - half_t),
        (cx + a, cy + half_t),
        (cx + half_t, cy + half_t),
        (cx + half_t, cy + a),
        (cx - half_t, cy + a),
        (cx - half_t, cy + half_t),
        (cx - a, cy + half_t)
    ]
    return {"type": fig_type, "center": center, "area": area,
            "thickness": t, "arm_half_length": a, "vertices": vertices}


def figure_generator(fig_type, center, area):
    if fig_type == "square":
        return square_generator(fig_type, center, area)
    elif fig_type == "circle":
        return circle_generator(fig_type, center, area)
    elif fig_type == "cross":
        return cross_generator(fig_type, center, area)
    else:
        raise ValueError(f"Unknown figure type: {fig_type}")


def rasterize_circle(center, radius, grid_size=64):
    grid_x, grid_y = np.meshgrid(np.arange(grid_size) + 0.5, np.arange(grid_size) + 0.5)
    dist = np.sqrt((grid_x - center[0])**2 + (grid_y - center[1])**2)
    mask = dist <= radius
    return mask


def rasterize_polygon(vertices, grid_size=64):
    grid_x, grid_y = np.meshgrid(np.arange(grid_size) + 0.5, np.arange(grid_size) + 0.5)
    points = np.vstack((grid_x.ravel(), grid_y.ravel())).T
    path = Path(vertices)
    mask = path.contains_points(points)
    return mask.reshape((grid_size, grid_size))


def sample_discrete_map(figures, grid_size=64):
    grid = np.ones((grid_size, grid_size), dtype=bool)
    for fig_item in figures:
        ftype = fig_item["type"]
        if ftype in ("square", "cross"):
            mask = rasterize_polygon(fig_item["vertices"], grid_size)
            grid[mask] = 0
        elif ftype == "circle":
            mask = rasterize_circle(fig_item["center"], fig_item["radius"], grid_size)
            grid[mask] = 0
    return grid


def sample_random_parameters(scale):
    total_area = np.random.uniform(750 * scale, 1500 * scale)
    n_figures = np.random.randint(10 * scale , 31 * scale)
    types = ["square", "circle", "cross"]
    weights = np.random.rand(3)
    type_ratios = dict(zip(types, weights))
    return total_area, n_figures, type_ratios


def generate_beta_figures(len_side=64):
    total_area, n_figures, type_ratios = sample_random_parameters((len_side // 64) ** 2)
    figures = sample_map(total_area, n_figures, type_ratios, figure_generator, len_side=len_side)
    figures = sample_discrete_map(figures, grid_size=len_side)
    return figures & generate_beta(len_side).astype(bool)
