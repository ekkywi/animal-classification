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

## Model plan

1. Custom CNN baseline, trained from scratch.
2. VGG16 ImageNet, replace the 1000-class head with 4 classes, freeze the backbone, train the new head.
3. VGG16 ImageNet, replace the head, freeze early layers, fine-tune the last 4 `Conv2D` layers plus the new head.

VGG16 is the transfer-learning backbone because its layers are sequential and easy to name. Count `Conv2D` layers, not every Keras object such as pooling.

Do not switch the main comparison to ResNet, MobileNet, or Inception unless the user asks.

For VGG preprocessing, keep train and inference consistent. Input size is 224x224.

## Current status

Done:

- dataset check
- duplicate-aware split

Not started:

- dataset loader
- baseline training
- VGG experiments
- evaluation comparison
- multi-interface demo

## Git

- Do not commit `.venv/`, raw images, checkpoints, or `docs/internal/`.
- Empty folders are kept with `.gitkeep`.
- Commit or push only when the user asks.

## Next step

After the user is ready to code again, start with a data loader that reads `data/splits/split_seed42.json`, resizes to 224, and keeps the saved train/val/test membership.
