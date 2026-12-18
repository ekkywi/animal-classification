# AGENTS.md — animal-classification

Read this file first when continuing the project on any machine.

## Purpose

Image classification for four animal classes: buffalo, elephant, rhino, zebra.
TensorFlow/Keras. Not object detection unless the user asks for it.

Public files, including this one, describe the repository as an image-classification project. Do not describe it as coursework in README, code comments, notebooks, rules, or skills.

## User working style

- The user writes code manually.
- Guide with the next small step. Do not expand into unsolicited refactors, extra comments, or large generated implementations unless the user asks.
- Speak to the user in Indonesian, concise and practical.
- Do not assume the user wants the agent to finish the whole pipeline in one pass.

## Environment

- Python 3.14 via `/usr/bin/python3.14`
- `python3` on the original machine may point to pyenv 3.13; do not recreate the venv with that default.
- Activate `.venv` before running scripts.
- Install from `requirements.txt`.

```bash
/usr/bin/python3.14 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Layout

Keep this structure unless the user asks to change it:

```text
animal-classification/
├── README.md
├── AGENTS.md
├── requirements.txt
├── data/raw/<class>/
├── data/splits/split_seed42.json
├── notebooks/
├── src/data_check.py
├── src/data_split.py
├── src/data_loader.py
├── src/model_cnn.py
├── src/train_baseline.py
├── experiments/
└── docs/public/
```

`docs/internal/` is local-only and gitignored.

## Dataset rules

- Raw images: `data/raw/{buffalo,elephant,rhino,zebra}/`
- Do not commit images.
- Exact duplicates were found within class. Split uses one file per MD5 hash.
- Do not rebuild the split unless the user asks. Reuse `data/splits/split_seed42.json`.
- Current unique counts: buffalo 1000, elephant 994, rhino 981, zebra 976.
- Split counts: train 2767, val 592, test 592. Overlap must stay 0.
- Test data is not used for tuning.
- Loader: `src/data_loader.py` reads the saved split, converts to RGB, resizes to 224x224, and scales to `[0, 1]`.
- Smoke test: `python src/data_loader.py` should print train shape `(2767, 224, 224, 3)` and labels `0..3`.
- Do not reshuffle split membership in the loader.
- Baseline CNN may keep `[0, 1]` scaling. VGG ImageNet must use matching ImageNet preprocessing at train and inference time.
- Training must not load the full train and val arrays into RAM on low-memory machines. Use the `tf.data` path in `src/train_baseline.py`.

## Baseline CNN

- Architecture: `src/model_cnn.py`
- Blocks: Conv32 → Pool → Conv64 → Pool → Conv128 → Pool → GlobalAveragePooling → Dropout 0.3 → Dense 4 softmax
- Parameters: about 93,764, all trainable
- Training entrypoint: `python -m src.train_baseline`
- Uses `tf.data` from the saved split, batch size 16, Adam `1e-3`, 5 epochs for the first smoke run
- Output checkpoint: `experiments/baseline_cnn/model.keras`
- Loading both full train and val arrays at once previously caused an OOM kill; keep the streaming dataset path

## Model plan

1. Custom CNN baseline, trained from scratch.
2. VGG16 ImageNet, replace the 1000-class head with 4 classes, freeze the backbone, train the new head.
3. VGG16 ImageNet, replace the head, freeze early layers, fine-tune the last 4 `Conv2D` layers plus the new head.

VGG16 is the transfer-learning backbone because its layers are sequential and easy to name. Count `Conv2D` layers, not every Keras object such as pooling.

Construction rules for the two VGG runs:

- Use `VGG16(weights="imagenet", include_top=False, input_shape=(224, 224, 3))`.
- Drop the original 1000-class head and add a new 4-class head.
- Comparison run: set the whole backbone `trainable=False`; train only the new head.
- Main run: keep early layers frozen; set the last 4 `Conv2D` layers and the new head to `trainable=True`.
- Print layer name, pretrained status, and `trainable` before training.
- Use a smaller learning rate for fine-tuning than for head-only training.
- Keep train and inference preprocessing identical.

Do not switch the main comparison to ResNet, MobileNet, or Inception unless the user asks.

For VGG preprocessing, keep train and inference consistent. Input size is 224x224.

## Current status

Done:

- dataset check
- duplicate-aware split
- dataset loader and 224 resize
- custom CNN architecture
- memory-safe baseline training script

Not finished:

- successful baseline checkpoint in `experiments/baseline_cnn/`
- VGG experiments
- evaluation comparison
- multi-interface demo

## Git

- Do not commit `.venv/`, raw images, checkpoints, or `docs/internal/`.
- Empty folders are kept with `.gitkeep`.
- Commit or push only when the user asks.

## Next step

Run `python -m src.train_baseline` until `experiments/baseline_cnn/model.keras` exists. Reuse `data/splits/split_seed42.json`. Do not rebuild the split. After the baseline checkpoint is saved, continue with VGG16 ImageNet head-only training.
