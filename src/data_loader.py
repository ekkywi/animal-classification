from pathlib import Path
import json
import os

import numpy as np
from PIL import Image

DATA_ROOT = Path(os.environ.get("ANIMAL_DATA_ROOT", "data/raw"))
SPLIT_PATH = Path("data/splits/split_seed42.json")
IMAGE_SIZE = 224


def load_split(path: Path = SPLIT_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_image(rel_path: str, image_size: int = IMAGE_SIZE) -> np.ndarray:
    path = DATA_ROOT / rel_path
    with Image.open(path) as image:
        image = image.convert("RGB")
        image = image.resize((image_size, image_size))
        array = np.asarray(image, dtype=np.float32) / 255.0
    return array


def load_split_arrays(split_name: str) -> tuple[np.ndarray, np.ndarray]:
    payload = load_split()
    items = payload["splits"][split_name]

    images = []
    labels = []
    for item in items:
        images.append(load_image(item["path"]))
        labels.append(item["label"])

    return np.stack(images), np.asarray(labels, dtype=np.int64)


if __name__ == "__main__":
    x_train, y_train = load_split_arrays("train")
    print("train images:", x_train.shape)
    print("train labels:", y_train.shape)
    print("label min/max:", y_train.min(), y_train.max())