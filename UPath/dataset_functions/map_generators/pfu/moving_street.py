import numpy as np
import os
import glob
import random
from PIL import Image
from pathlib import Path
from skimage.filters import threshold_otsu


THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = THIS_FILE.parent.parent.parent.parent
MP_DIR = PROJECT_ROOT / "utils" / "street-png"


def generate_moving_street(len_side=64):
    """
    Generate a cropped city image using the technique described in
    https://github.com/omron-sinicx/planning-datasets/tree/7f8953c4b0f511c2cc03410abfdb3687d54deafb.
    """
    # Ищем все подходящие файлы

    image_files = list(MP_DIR.glob(f"{len_side * 4}.png"))
    random_file = random.choice(image_files)

    img = Image.open(random_file).convert("L").resize((len_side * 4, len_side * 4))

    left = np.random.randint(0, len_side * 2)
    top = np.random.randint(0, len_side * 2)
    cropped = img.crop((left, top, left + len_side * 2, top + len_side * 2))
    resized = cropped.resize((len_side, len_side))
    image_array = np.asarray(resized, dtype=np.float32)

    threshold = threshold_otsu(image_array)
    binary_map = np.zeros_like(image_array, dtype=bool)
    binary_map[image_array > threshold] = 1

    return binary_map
