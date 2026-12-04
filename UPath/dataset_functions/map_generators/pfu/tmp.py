import numpy as np
import random
import os
from pathlib import Path
from skimage.util import montage as montage2d


THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = THIS_FILE.parent.parent.parent.parent
MP_DIR = PROJECT_ROOT / "utils" / "MP"

def generate_tmp(len_side=64):
    input_dir = MP_DIR / f"{len_side // 2}"
    all_tensor_files = [d for d in os.listdir(input_dir)]
    selected_types = random.choices(all_tensor_files, k=4)

    selected_maps = []
    for file_name in selected_types:
        file_path = input_dir + file_name
        tensor = np.load(file_path)
        selected_maps.append(tensor[random.randint(0, tensor.shape[0]-1)])

    selected_maps_array = np.array(selected_maps)
    combined_map = montage2d(selected_maps_array, grid_shape=(2, 2), padding_width=0)

    return combined_map
