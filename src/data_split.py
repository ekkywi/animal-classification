from pathlib import Path
from collections import defaultdict
import hashlib
import json
import random

DATA_ROOT = Path("data/raw")
SPLIT_PATH = Path("data/splits/split_seed42.json")
CLASS_NAMES = [
    "buffalo",
    "elephant",
    "rhino",
    "zebra",
]
IMG_EXTS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
}

SEED = 42
VAL_RATIO = 0.15
TEST_RATIO = 0.15


def md5_file(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def list_unique_images(class_name: str) -> list[str]:
    class_dir = DATA_ROOT / class_name
    files = sorted(
        p for p in class_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMG_EXTS
    )
    
    hashes = defaultdict(list)
    for path in files:
        hashes[md5_file(path)].append(path.name)

    kept = []
    for names in hashes.values():
        names = sorted(names)
        kept.append(f"{class_name}/{names[0]}")
    return sorted(kept)


def split_class(paths: list[str], rng: random.Random) -> dict[str, list[str]]:
    paths = paths[:]
    rng.shuffle(paths)

    n = len(paths)
    n_test = max(1, int(round(n * TEST_RATIO)))
    n_val = max(1, int(round(n * VAL_RATIO)))

    test = paths[:n_test]
    val = paths[n_test:n_test + n_val]
    train = paths[n_test + n_val:]
    return {"train": train, "val": val, "test": test}


def main() -> None:
    rng = random.Random(SEED)
    splits = {"train": [], "val": [], "test": []}

    print("=== Gambar unik per kelas ===")
    for label, class_name in enumerate(CLASS_NAMES):
        paths = list_unique_images(class_name)
        print(f"{class_name}: {len(paths)}")

        parts = split_class(paths, rng)
        for split_name, split_paths in parts.items():
            for rel in split_paths:
                splits[split_name].append({"path": rel, "label": label})
    
    for split_name in splits:
        rng.shuffle(splits[split_name])

    payload = {
        "seed": SEED,
        "class_names": CLASS_NAMES,
        "splits": splits,
    }

    SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SPLIT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== Jumlah split ===")
    for split_name, items in splits.items():
        print(f"{split_name}: {len(items)}")

    train_paths = {x["path"] for x in splits["train"]}
    val_paths = {x["path"] for x in splits["val"]}
    test_paths = {x["path"] for x in splits["test"]}

    print("\n=== Cek overlap ===")
    print("train ∩ val :", len(train_paths & val_paths))
    print("train ∩ test:", len(train_paths & test_paths))
    print("val ∩ test  :", len(val_paths & test_paths))
    print("tersimpan di:", SPLIT_PATH)


if __name__ == "__main__":
    main()