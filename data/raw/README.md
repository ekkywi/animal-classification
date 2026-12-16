# Dataset — Animal Classification

Put images here. Image files are gitignored. This `README.md` may be committed.

## Source

- Dataset: [Animal Classification](https://www.kaggle.com/datasets/ayushv322/animal-classification)
- Author page: Ayush Verma
- License stated on the dataset page: CC0 Public Domain
- Images were collected from sources such as Google, Pexels, Pixabay, and Unsplash

## Layout

One subfolder per class. Names must stay lowercase and match the split file:

```text
raw/
├── buffalo/
├── elephant/
├── rhino/
└── zebra/
```

Expected raw size: 1000 `.jpg` images per class, 4000 images total.

Supported formats: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`.

## Local checks already recorded

Run from the repository root:

```bash
python src/data_check.py
```

Observed result on the current copy:

- 4000 files, 0 corrupt, all RGB
- width is 400 px; height varies
- 49 exact duplicate pairs, all within the same class
- 0 cross-class exact duplicates

Exact duplicate extras are excluded by `src/data_split.py`. Original files can stay on disk.

After duplicate removal: 3951 images.

| Class | Raw | Unique |
|-------|----:|-------:|
| buffalo | 1000 | 1000 |
| elephant | 1000 | 994 |
| rhino | 1000 | 981 |
| zebra | 1000 | 976 |

## Split

Do not rearrange files by hand for train/val/test. The split lives in `data/splits/split_seed42.json`.
Paths in that file are relative to `data/raw/`.

`src/data_loader.py` reads those paths, converts images to RGB, resizes them to 224x224, and scales pixels to `[0, 1]`.
