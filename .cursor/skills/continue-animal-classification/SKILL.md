---
name: continue-animal-classification
description: Continues the animal-classification TensorFlow project from its saved status, dataset split, and VGG16 transfer-learning plan. Use when resuming work, switching machines, checking project rules, or deciding the next implementation step.
---

# Continue animal classification

## First reads

1. `AGENTS.md`
2. `README.md`
3. `data/raw/README.md`
4. `src/data_loader.py` for image loading and resize behavior
5. `src/model_cnn.py`, `src/train_baseline.py`, and `notebooks/01_baseline_cnn.ipynb` for the baseline CNN
6. `src/model_vgg.py`, `src/train_vgg.py`, `src/train_vgg_finetune.py`, `src/train_vgg_continue.py`, `src/evaluate.py`, and `notebooks/02_vgg16_head_only.ipynb` / `02b_vgg16_head_only_extra.ipynb` / `03_vgg16_finetune.ipynb` for VGG16 head-only, fine-tune, evaluation helpers, and the local/Colab workflow
7. `src/data_check.py` and `src/data_split.py` only if data or split questions appear

If `docs/internal/PROGRESS.md` exists on this machine, read it for local status. Do not copy internal notes into public files.

## Resume checklist

- Confirm `.venv` uses Python 3.14.
- Confirm raw images exist under `data/raw/{buffalo,elephant,rhino,zebra}/`.
- Confirm `data/splits/split_seed42.json` exists and still has train/val/test overlap 0.
- Confirm `python src/data_loader.py` still prints train shape `(2767, 224, 224, 3)`.
- Confirm baseline training uses `python -m src.train_baseline` with `tf.data`, not full in-memory arrays.
- Baseline uses `scale=True` (`[0, 1]`); VGG uses `scale=False` (`[0, 255]`) with `preprocess_input` inside the model.
- Heavy VGG training runs on Colab; set `ANIMAL_DATA_ROOT` before importing `src` modules there.
- On a new machine, download needed checkpoints from Drive into `experiments/<run>/model.keras`; they are git-ignored.
- Continue from the first unfinished item in `AGENTS.md`.
- Keep the user in the loop. They write code manually unless they ask the agent to implement.

## Current unfinished work

Validation results so far (best epoch by val loss, Colab): baseline CNN 0.819 (80 epochs), VGG16 head-only 0.985, head-only +10 epochs control 0.981, VGG16 fine-tune 0.992. Notebooks 01, 02, 02b, 03, and 04 are committed with outputs. Test results (used once, do not re-run notebook 04): baseline 0.786, head-only 0.981, fine-tune 0.985; fine-tune vs head-only is not significant (9 vs 11 wrong, McNemar p = 0.73), so do not claim that unfreezing improves the model. Checkpoints are in Drive under `MyDrive/Projects/animal-classification/<run>/`, not in git.

1. Demo with two interfaces, using the fine-tune model. Do not add augmentation or change the architecture.

## Do not

- Recreate the split without a user request.
- Change the main backbone away from VGG16 unless asked.
- Load full train and val arrays into RAM for baseline training on low-memory machines.
- Commit `docs/internal/`, raw images, or `.venv/`.
- Describe the repository as coursework in public files.
