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
│   └── data_split.py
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

## Split snapshot

After duplicate removal, 3951 images remain.

| Split | Count |
|-------|------:|
| train | 2767 |
| val | 592 |
| test | 592 |

The same split is intended for every later experiment. Test data is not used for tuning.

## Next work

1. Load the saved split and prepare image tensors.
2. Train the custom CNN baseline.
3. Train VGG16 ImageNet with a replaced head and frozen backbone.
4. Fine-tune the last VGG16 convolutional layers.
5. Compare metrics on the held-out test split.

## Notes

- Do not commit `data/raw/` images, `.venv/`, or model checkpoints.
- Keep `docs/internal/` local.
