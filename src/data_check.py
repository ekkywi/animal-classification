from pathlib import Path
from collections import Counter, defaultdict
import hashlib

from PIL import Image

DATA_ROOT = Path("data/raw")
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


def md5_file(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def main() -> None:
    if not DATA_ROOT.exists():
        raise FileNotFoundError(f"Folder data tidak ditemukan: {DATA_ROOT.resolve()}")
    
    total_files =  0
    corrupt = []
    modes = Counter()
    sizes = []
    hashes = defaultdict(list)

    print("=== Jumlah file per kelas ===")
    for class_name in CLASS_NAMES:
        class_dir = DATA_ROOT / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Folder kelas tidak ditemukan: {class_dir}")

        files = sorted(
            p for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMG_EXTS
        )
        print(f"{class_name}: {len(files)}")
        total_files += len(files)

        for path in files:
            rel = f"{class_name}/{path.name}"
            try:
                with Image.open(path) as image:
                    image.load()
                    modes[image.mode] += 1
                    sizes.append(image.size)
            except Exception as exc:
                corrupt.append((rel, str(exc)))
                continue

            hashes[md5_file(path)].append(rel)
    print("\n=== Ringkasan ===")
    print("total file:", total_files)
    print("file rusak:", len(corrupt))
    print("mode warna:", dict(modes))

    if sizes:
        widths = [w for w, _ in sizes]
        heights = [h for _, h in sizes]
        print("lebar min/max:", min(widths), max(widths))
        print("tinggi min/max:", min(heights), max(heights))
        print("jumlah ukuran unik:", len(set(sizes)))

    dup_groups = [paths for paths in hashes.values() if len(paths) > 1]
    extra_dup = sum(len(paths) - 1 for paths in dup_groups)
    cross_class = sum(
        1 for paths in dup_groups
        if len({p.split("/")[0] for p in paths}) > 1
    )

    print("hash unik:", len(hashes))
    print("grup duplikat:", len(dup_groups))
    print("file duplikat:", extra_dup)
    print("duplikat lintas kelas:", cross_class)

    if corrupt:
        print("\n=== Contoh file rusak ===")
        for item in corrupt[:10]:
            print(item)

    if dup_groups:
        print("\n=== Contoh grup duplikat ===")
        for paths in dup_groups[:10]:
            print(paths)


if __name__ == "__main__":
    main()