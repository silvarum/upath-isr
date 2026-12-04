import numpy as np
from PIL import Image
from skimage.filters import threshold_otsu
import random
from pathlib import Path


THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = THIS_FILE.parent.parent.parent.parent
BALDURS_DIR = PROJECT_ROOT / "utils" / "bg512-png"


def generate_baldurs_gate(len_side=64):
    """
    Generates a traversability map from a 512x512
    Baldur’s Gate PNG and rotates it by k x 90°
    """

    image_files = list(BALDURS_DIR.glob("*.png"))
    random_file = random.choice(image_files)

    img = Image.open(random_file).convert("L").resize((len_side, len_side))
    image_array = np.asarray(img, dtype=np.float32)
    image_array = np.rot90(image_array, k=np.random.choice([1, 2, 3]))

    threshold = threshold_otsu(image_array)
    binary_map = np.zeros_like(image_array, dtype=bool)
    binary_map[image_array > threshold] = 1

    return binary_map
