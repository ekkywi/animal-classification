# animal-classification

Image classification for four animal classes using TensorFlow/Keras.

- **Baseline:** custom CNN trained from scratch
- **Comparison:** VGG16 with ImageNet weights, frozen backbone, new classification head
- **Main model:** VGG16 ImageNet with fine-tuning on the last convolutional layers

The user writes project code manually. Keep changes small and aligned with the current stage.

## Project layout

```text
animal-classification/
├── README.md
├── AGENTS.md
├── requirements.txt
├── data/
│   ├── raw/                 # class folders, images not stored in git
│   └── splits/              # reproducible split manifests
├── notebooks/
├── src/
│   ├── data_check.py
│   ├── data_split.py
│   └── data_loader.py
├── experiments/
└── docs/
    └── public/
```

## Requirements

- Python 3.14
- See `requirements.txt`

```bash
/usr/bin/python3.14 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

If `python3` points to another version, create the venv with `/usr/bin/python3.14` explicitly.

## Dataset

Place images here:

```text
data/raw/<class_name>/
```

Class folder names:

- `buffalo`
- `elephant`
- `rhino`
- `zebra`

Source, license, and local checks: `data/raw/README.md`.

A reproducible split is stored at `data/splits/split_seed42.json`.

## Current scripts

Check image counts, corrupt files, color mode, size, and exact duplicates:

```bash
python src/data_check.py
```

Build the stratified train/validation/test split after dropping exact duplicate extras:

```bash
python src/data_split.py
```

Load the saved split, convert images to RGB, resize to 224x224, and scale pixels to `[0, 1]`:

```bash
python src/data_loader.py
```

Recorded smoke-test output:

```text
train images: (2767, 224, 224, 3)
train labels: (2767,)
label min/max: 0 3
```

`src/data_loader.py` keeps the saved train/val/test membership. It currently loads a full split into memory. VGG experiments will need ImageNet preprocessing later; the baseline CNN can use the current `[0, 1]` scaling.

## Split snapshot

After duplicate removal, 3951 images remain.

| Split | Count |
|-------|------:|
| train | 2767 |
| val | 592 |
| test | 592 |

The same split is intended for every later experiment. Test data is not used for tuning.

## Next work

1. Train the custom CNN baseline.
2. Train VGG16 ImageNet with a replaced head and frozen backbone.
3. Fine-tune the last VGG16 convolutional layers.
4. Compare metrics on the held-out test split.

## Notes

- Do not commit `data/raw/` images, `.venv/`, or model checkpoints.
- Keep `docs/internal/` local.
