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
├── src/model_vgg.py
├── src/train_vgg.py
├── src/train_vgg_finetune.py
├── src/evaluate.py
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
- `DATA_ROOT` in `src/data_loader.py` reads `ANIMAL_DATA_ROOT` (default `data/raw`). Set it before importing `src` modules.
- `make_dataset(split, shuffle, scale=True)` in `src/train_baseline.py`: `scale=True` gives `[0, 1]` for the baseline CNN; `scale=False` keeps `[0, 255]` for VGG. Use the same `scale` for train, val, test, and demo inference.

## Checkpoint policy

- Every model keeps the checkpoint with the lowest validation loss (`ModelCheckpoint(monitor="val_loss", save_best_only=True)`), not the last epoch. `history.json` still holds every epoch, and the training summary prints the best epoch.
- Do not call `model.save` after `fit` to the same path; it would overwrite the best checkpoint with the last epoch.
- The same policy applies to baseline (`train_baseline.py`), head-only, and fine-tune so the comparison is fair.
- Validation picks the epoch. The final comparison numbers come from the test split, used once. State the best epoch in the report.

## Local and Colab workflow

- Code is edited and smoke-tested locally. Heavy training (VGG) runs on Colab GPU; local CPU overheats (about 91 °C) on VGG16.
- `src/` is the single source of truth. Notebooks only set paths and call functions such as `src.train_vgg.main(epochs, learning_rate, run_dir)`.
- Colab flow: git clone or pull the public repository, extract `MyDrive/Projects/animal-classification/raw.zip` to `/content/data`, set `ANIMAL_DATA_ROOT=/content/data/raw`, train, copy `experiments/<run>/` back to the same Drive folder.
- `data/splits/split_seed42.json` is tracked, so Colab reuses the same split.
- `*.zip`, checkpoints, and raw images are git-ignored.
- Notebook: `notebooks/02_vgg16_head_only.ipynb` runs on both local and Colab. It trains, plots curves, reports validation metrics, and copies the run folder to Drive.
- After a Colab run, save the executed notebook with its outputs (File → Save a copy in GitHub, or download the .ipynb into `notebooks/`) and commit it with outputs so figures match the code. Checkpoints stay out of git.
- `src/evaluate.py` provides `plot_history`, `predict_split`, `plot_confusion_matrix`, and `report_text`. Notebooks call these; do not copy plotting code into notebooks.
- Use the val split while tuning; use the test split once for the final comparison.

## Baseline CNN

- Architecture: `src/model_cnn.py`
- Blocks: Conv32 → Pool → Conv64 → Pool → Conv128 → Pool → GlobalAveragePooling → Dropout 0.3 → Dense 4 softmax
- Parameters: about 93,764, all trainable
- Training entrypoint: `python -m src.train_baseline`, or `src.train_baseline.main(epochs, learning_rate, run_dir)` from a notebook; it returns the Keras history
- Uses `tf.data` from the saved split, batch size 16, Adam `1e-3`, 30 epochs by default (random initialization needs more epochs than the VGG runs)
- Output: `experiments/baseline_cnn/model.keras` (best epoch by val loss) and `history.json` (every epoch)
- Evaluation must call `predict_split(model, split, scale=True)` for the baseline
- Notebook: `notebooks/01_baseline_cnn.ipynb` (same setup and evaluation cells as 02/03); run it on Colab, since CPU takes about 100 s per epoch
- The earlier 5-epoch CPU smoke run (last-epoch checkpoint, train acc 0.489, val acc 0.503, underfit) is superseded by the 30-epoch run
- Loading both full train and val arrays at once previously caused an OOM kill; keep the streaming dataset path

## VGG16 head-only

- Architecture: `src/model_vgg.py` (`build_vgg16_head_only`): `vgg16.preprocess_input` inside the model, frozen VGG16 backbone, GlobalAveragePooling → Dropout 0.3 → Dense 4 softmax
- Parameters: trainable 2,052; non-trainable 14,714,688
- Training entrypoint: `python -m src.train_vgg`, or `src.train_vgg.main(epochs, learning_rate, run_dir)` from a notebook; it returns the Keras history
- Defaults: 10 epochs, Adam `1e-3`, `scale=False`, output `experiments/vgg16_head_only/` (`model.keras` = best epoch by val loss, `history.json` = all epochs)
- The earlier 5-epoch run (last-epoch checkpoint, val acc 0.975) is superseded; re-run notebook 02 on Colab to refresh the checkpoint and outputs
- If val accuracy stays near chance after one epoch, try learning rate `1e-4`
## VGG16 fine-tune

- `unfreeze_last_conv_layers(model, num_layers=4)` in `src/model_vgg.py`: freeze the whole `vgg16` backbone, then make the last 4 `Conv2D` layers trainable (`block4_conv3`, `block5_conv1`, `block5_conv2`, `block5_conv3`). Pooling is not counted. Prints layer name, `pretrained:imagenet`, and `trainable`.
- Trainable params after unfreezing: 9,441,284. If the count is 2,052 the unfreeze did not apply.
- Training entrypoint: `python -m src.train_vgg_finetune`, or `src.train_vgg_finetune.main(epochs, learning_rate, init_path, run_dir)` from a notebook; it returns the Keras history.
- Starts from the best head-only checkpoint (`init_path`), recompiles after unfreezing, Adam `1e-5`, 10 epochs, `scale=False`, output `experiments/vgg16_finetune/` (best epoch by val loss).
- On Colab, `init_path` points to `MyDrive/Projects/animal-classification/vgg16_head_only/model.keras`. Run notebook 02 before 03.
- Same epochs per stage (10 and 10), but fine-tune starts from the head-only result, so its total is longer; note this in comparisons. Differences of about 0.2% on 592 val images are noise.
- Notebook: `notebooks/03_vgg16_finetune.ipynb` (same setup and evaluation cells as 02, plus a head-only vs fine-tune table).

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
- baseline script with best-checkpoint policy, 30 epochs, parameterized `main` (`src/train_baseline.py`) and `notebooks/01_baseline_cnn.ipynb`
- local 5-epoch smoke checkpoint `experiments/baseline_cnn/model.keras` (git-ignored, val acc 0.503, superseded)
- VGG16 head-only (val acc 0.981, best epoch 6) and fine-tune (val acc 0.993, best epoch 10) Colab runs with best checkpoints, notebooks 02 and 03 committed with outputs
- VGG16 head-only model and training script (`src/model_vgg.py`, `src/train_vgg.py`)
- VGG16 fine-tune code (`unfreeze_last_conv_layers`, `src/train_vgg_finetune.py`)
- hybrid local/Colab notebooks 01, 02, and 03
- evaluation helpers in `src/evaluate.py` and evaluation cells in each notebook

Not finished:

- run `notebooks/01_baseline_cnn.ipynb` on Colab (30 epochs, best checkpoint) and commit it with outputs
- evaluation comparison on the test split (baseline, head-only, fine-tune; test used once)
- multi-interface demo

## Git

- Do not commit `.venv/`, raw images, checkpoints, or `docs/internal/`.
- Empty folders are kept with `.gitkeep`.
- Commit or push only when the user asks.

## Next step

Push the repository, then run `notebooks/01_baseline_cnn.ipynb` on Colab GPU (30 epochs, best checkpoint by val loss). Save the executed notebook with outputs and commit it. Reuse `data/splits/split_seed42.json`. Do not rebuild the split. Then evaluate the three best checkpoints once on the test split, in one comparison notebook, and start the demo with the fine-tune model.
