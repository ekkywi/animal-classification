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
├── notebooks/01_baseline_cnn.ipynb
├── notebooks/02_vgg16_head_only.ipynb
├── notebooks/02b_vgg16_head_only_extra.ipynb
├── notebooks/03_vgg16_finetune.ipynb
├── notebooks/04_compare_test.ipynb
├── src/data_check.py
├── src/data_split.py
├── src/data_loader.py
├── src/model_cnn.py
├── src/train_baseline.py
├── src/model_vgg.py
├── src/train_vgg.py
├── src/train_vgg_finetune.py
├── src/train_vgg_continue.py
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
- Notebooks `01_baseline_cnn`, `02_vgg16_head_only`, and `03_vgg16_finetune` run on both local and Colab. Each trains, plots curves, reports validation metrics, and copies the run folder to Drive. 01 and 02 are independent; 03 needs the head-only checkpoint from 02.
- Drive layout: `MyDrive/Projects/animal-classification/{raw.zip, baseline_cnn/, vgg16_head_only/, vgg16_head_only_extra/, vgg16_finetune/, compare_test/}`; each training run folder has `model.keras`, `history.json`, `history.png`, `confusion_matrix_val.png`, `report_val.txt`; `compare_test/` holds the test results from notebook 04.
- Continuing on another machine: clone, venv, `pip install -r requirements.txt`. Colab needs nothing else. For local demo or smoke tests, download the needed `model.keras` from Drive into `experiments/<run>/` and unzip `raw.zip` into `data/`. Checkpoints and images are not in git.
- After a Colab run, save the executed notebook with its outputs (File → Save a copy in GitHub, or download the .ipynb into `notebooks/`) and commit it with outputs so figures match the code. Checkpoints stay out of git.
- `src/evaluate.py` provides `plot_history`, `predict_split`, `plot_confusion_matrix`, `report_text`, `summarize`, `compare_paired`, and `plot_errors`. Notebooks call these; do not copy plotting code into notebooks.
- Use the val split while tuning; use the test split once for the final comparison.

## Baseline CNN

- Architecture: `src/model_cnn.py`
- Blocks: Conv32 → Pool → Conv64 → Pool → Conv128 → Pool → GlobalAveragePooling → Dropout 0.3 → Dense 4 softmax
- Parameters: about 93,764, all trainable
- Training entrypoint: `python -m src.train_baseline`, or `src.train_baseline.main(epochs, learning_rate, run_dir)` from a notebook; it returns the Keras history
- Uses `tf.data` from the saved split, batch size 16, Adam `1e-3`, 30 epochs by default in code (random initialization needs more epochs than the VGG runs); notebook 01 runs `main(epochs=80)`
- Output: `experiments/baseline_cnn/model.keras` (best epoch by val loss) and `history.json` (every epoch)
- Evaluation must call `predict_split(model, split, scale=True)` for the baseline
- Notebook: `notebooks/01_baseline_cnn.ipynb` (same setup and evaluation cells as 02/03); run it on Colab (about 7 s per epoch on GPU, about 100 s on CPU)
- 80-epoch Colab run (committed with outputs): best epoch 73, val acc 0.819, val loss 0.496; 107 of 592 wrong. Zebra F1 0.969, buffalo 0.829, rhino 0.753, elephant 0.727. Validation loss was still falling slowly at epoch 80, so the baseline is mildly underfit. It is a deliberately small model trained from scratch and is not tuned to match VGG16. Do not add augmentation or change the architecture; that would change the comparison.
- The earlier 5-epoch CPU smoke run (last-epoch checkpoint, val acc 0.503) is superseded
- Loading both full train and val arrays at once previously caused an OOM kill; keep the streaming dataset path

## VGG16 head-only

- Architecture: `src/model_vgg.py` (`build_vgg16_head_only`): `vgg16.preprocess_input` inside the model, frozen VGG16 backbone, GlobalAveragePooling → Dropout 0.3 → Dense 4 softmax
- Parameters: trainable 2,052; non-trainable 14,714,688
- Training entrypoint: `python -m src.train_vgg`, or `src.train_vgg.main(epochs, learning_rate, run_dir)` from a notebook; it returns the Keras history
- Defaults: 10 epochs, Adam `1e-3`, `scale=False`, output `experiments/vgg16_head_only/` (`model.keras` = best epoch by val loss, `history.json` = all epochs)
- Colab run (committed with outputs): best epoch 8, val acc 0.985, val loss 0.0626; 9 of 592 wrong. Val loss was flat from epoch 5 to 10 (0.056 to 0.078 with noise).
- If val accuracy stays near chance after one epoch, try learning rate `1e-4`

## VGG16 fine-tune

- `unfreeze_last_conv_layers(model, num_layers=4)` in `src/model_vgg.py`: freeze the whole `vgg16` backbone, then make the last 4 `Conv2D` layers trainable (`block4_conv3`, `block5_conv1`, `block5_conv2`, `block5_conv3`). Pooling is not counted. Prints layer name, `pretrained:imagenet`, and `trainable`.
- Trainable params after unfreezing: 9,441,284. If the count is 2,052 the unfreeze did not apply.
- Training entrypoint: `python -m src.train_vgg_finetune`, or `src.train_vgg_finetune.main(epochs, learning_rate, init_path, run_dir)` from a notebook; it returns the Keras history.
- Starts from the best head-only checkpoint (`init_path`), recompiles after unfreezing, Adam `1e-5`, 10 epochs, `scale=False`, output `experiments/vgg16_finetune/` (best epoch by val loss).
- On Colab, `init_path` points to `MyDrive/Projects/animal-classification/vgg16_head_only/model.keras`. Run notebook 02 before 03.
- Same epochs per stage (10 and 10), but fine-tune starts from the head-only result, so its total is longer; note this in comparisons. Differences of about 0.2% on 592 val images are noise.
- Colab run (committed with outputs): best epoch 10, val acc 0.992, val loss 0.0326; 5 of 592 wrong, against 9 for head-only. The gap is 4 images from one run per model, and the test split did not confirm it (see Test comparison). Val loss is noisy and the best epoch is the last one.
- Control run: `src/train_vgg_continue.py` (`main(epochs, learning_rate, init_path, run_dir)`) continues the best head-only checkpoint for 10 epochs with the backbone frozen, Adam `1e-3`, output `experiments/vgg16_head_only_extra/`. Notebook `notebooks/02b_vgg16_head_only_extra.ipynb` compares head-only, control, and fine-tune on the validation split only. Run it after 02 and 03. Report its result whichever way it goes; it is not part of the test comparison.
- Control result (committed with outputs): best epoch 7, val acc 0.981, val loss 0.0515; 11 of 592 wrong. Extra epochs with a frozen backbone did not improve validation accuracy. Because the test split shows no significant gap between fine-tune and head-only, do not use the control to claim a gain from unfreezing. The control uses Adam `1e-3` while fine-tune uses `1e-5`, so the learning rate is not isolated. Epoch selection by val acc instead of val loss changes the baseline by 3 images and the control by 2, and does not change the order of the models.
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

## Test comparison

Notebook 04 ran once on Colab and is committed with outputs. Do not re-run it. The result files (`results_test.json`, `paired_test.json`, confusion matrices, error examples) are in Drive under `compare_test/`; `experiments/` is git-ignored, so the committed notebook outputs are the record in the repository.

| Model | Best epoch | Test acc | Macro F1 | Wrong of 592 |
|---|---:|---:|---:|---:|
| Baseline CNN | 73 | 0.7855 | 0.7863 | 127 |
| VGG16 head-only | 8 | 0.9814 | 0.9815 | 11 |
| VGG16 fine-tune | 10 | 0.9848 | 0.9848 | 9 |

Paired test (exact McNemar on images where the two models differ):

- fine-tune vs head-only: 5 vs 3, p = 0.73
- fine-tune vs baseline: 121 vs 3, p < 0.0001
- head-only vs baseline: 119 vs 3, p < 0.0001

What the report may claim:

- Transfer learning is clearly better than the baseline (about 20 points of accuracy).
- Fine-tune and head-only are not distinguishable on the test split (2 images, p = 0.73). The validation gap (5 vs 9) shrank to 2 images on test. Do not claim that unfreezing the last 4 `Conv2D` layers improves the model. Say that frozen ImageNet features are already close to sufficient for these four classes.
- Fine-tune stays the main model for the demo because it was fixed as the main model before the test split was used.
- Validation numbers were optimistic, most for the baseline (val acc 0.819, test 0.786), because the epoch was chosen on validation.
- Errors: the baseline confuses buffalo, elephant, and rhino with each other (for example elephant to buffalo 26, rhino to elephant 26); zebra is easy (F1 0.958). Fine-tune errors are few and spread out; the examples show small animals far from the camera, several animals in one image, and unusual poses or crops.

## Current status

Done:

- dataset check
- duplicate-aware split
- dataset loader and 224 resize
- custom CNN architecture
- memory-safe baseline training script
- VGG16 head-only model and training script (`src/model_vgg.py`, `src/train_vgg.py`)
- VGG16 fine-tune code (`unfreeze_last_conv_layers`, `src/train_vgg_finetune.py`)
- hybrid local/Colab notebooks 01, 02, 02b, and 03, all run on Colab and committed with outputs
- notebook 04 (test comparison) run once on Colab and committed with outputs
- evaluation helpers in `src/evaluate.py` and evaluation cells in each notebook
- best-checkpoint policy for all three models

Validation results so far (best epoch by val loss):

| Model | Epochs | Best epoch | Val acc | Val loss |
|---|---:|---:|---:|---:|
| Baseline CNN | 80 | 73 | 0.819 | 0.496 |
| VGG16 head-only | 10 | 8 | 0.985 | 0.0626 |
| VGG16 head-only +10 (control) | 10 (from head-only) | 7 | 0.981 | 0.0515 |
| VGG16 fine-tune | 10 (from head-only) | 10 | 0.992 | 0.0326 |

Not finished:

- multi-interface demo with the fine-tune model (two interfaces, for example API and web)

## Git

- Do not commit `.venv/`, raw images, checkpoints, or `docs/internal/`.
- Empty folders are kept with `.gitkeep`.
- Commit or push only when the user asks.

## Next step

1. Build the demo with the fine-tune model; download `vgg16_finetune/model.keras` from Drive.

Reuse `data/splits/split_seed42.json`. Do not rebuild the split. Do not use the test split for tuning.
