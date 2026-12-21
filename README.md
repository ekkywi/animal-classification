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
│   ├── 01_baseline_cnn.ipynb
│   ├── 02_vgg16_head_only.ipynb
│   ├── 02b_vgg16_head_only_extra.ipynb
│   ├── 03_vgg16_finetune.ipynb
│   └── 04_compare_test.ipynb
├── src/
│   ├── data_check.py
│   ├── data_split.py
│   ├── data_loader.py
│   ├── model_cnn.py
│   ├── train_baseline.py
│   ├── model_vgg.py
│   ├── train_vgg.py
│   ├── train_vgg_finetune.py
│   ├── train_vgg_continue.py
│   └── evaluate.py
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

The data root defaults to `data/raw`. Set `ANIMAL_DATA_ROOT` to read images from another location, for example on Colab:

```bash
ANIMAL_DATA_ROOT=/content/data/raw python -m src.train_vgg
```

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
gambar train: (2767, 224, 224, 3)
label train: (2767,)
label min/maks: 0 3
```

`src/data_loader.py` keeps the saved train/val/test membership. It currently loads a full split into memory and is useful for smoke tests. Training should not load every image at once on machines with limited RAM.

## Custom CNN baseline

Inspect the baseline architecture:

```bash
python src/model_cnn.py
```

Expected final layer: `(None, 4)`.

Train with a memory-safe `tf.data` pipeline:

```bash
python -m src.train_baseline
```

`src/train_baseline.py` reads paths from `split_seed42.json`, decodes JPEG images per batch, resizes to 224x224, and scales to `[0, 1]`. `main(epochs, learning_rate, run_dir)` takes parameters and returns the Keras history.

Defaults:

- epochs: 30 by default; notebook 01 runs `main(epochs=80)` because the model starts from random weights
- batch size: 16
- optimizer: Adam `1e-3`
- loss: `sparse_categorical_crossentropy`
- output `experiments/baseline_cnn/`: `model.keras` (epoch with the lowest validation loss) and `history.json` (every epoch)

The summary after training prints the best epoch with its validation loss and accuracy.

Do not use the test split for this run. If training is killed by the OS, lower the batch size or free RAM first. On CPU an epoch takes about 100 seconds, so train with `notebooks/01_baseline_cnn.ipynb` on Colab.

An earlier 5-epoch CPU smoke run saved the last epoch (train accuracy 0.489, val accuracy 0.503) and showed the model was underfit.

The 80-epoch Colab run (`notebooks/01_baseline_cnn.ipynb`) kept epoch 73 (val loss 0.496, val accuracy 0.819). Validation loss was still falling slowly at epoch 80, so the baseline is mildly underfit. It is a small model trained from scratch and is not tuned to match VGG16.

`make_dataset(split_name, shuffle, scale=True)` scales pixels to `[0, 1]` for this CNN. VGG runs use `scale=False`.

## VGG16 head-only

Inspect the model (downloads ImageNet weights on first use):

```bash
python -m src.model_vgg
```

Expected: trainable params 2,052; non-trainable params 14,714,688.

The model takes raw pixels in `[0, 255]` and applies `vgg16.preprocess_input` inside the graph, so train, evaluation, and inference share the same preprocessing.

Train the new head with the backbone frozen:

```bash
python -m src.train_vgg
```

`main(epochs, learning_rate, run_dir)` in `src/train_vgg.py` takes parameters and returns the Keras history. Defaults: 10 epochs, Adam `1e-3`, output `experiments/vgg16_head_only/`:

- `model.keras`: the epoch with the lowest validation loss, not the last epoch
- `history.json`: metrics for every epoch

The summary after training prints the best epoch with its validation loss and accuracy.

VGG16 is slow on CPU and heats the machine. Use the Colab notebook below for training.

### Checkpoint policy

All three models (baseline, head-only, fine-tune) keep the checkpoint with the lowest validation loss (`ModelCheckpoint`, `save_best_only=True`). Validation picks the epoch; the final comparison uses the test split once. Earlier runs that saved the last epoch were replaced by the best-checkpoint runs in notebooks 01, 02, and 03.

## VGG16 fine-tune

`unfreeze_last_conv_layers(model, num_layers=4)` in `src/model_vgg.py` freezes the whole backbone, then makes the last 4 `Conv2D` layers trainable: `block4_conv3`, `block5_conv1`, `block5_conv2`, `block5_conv3`. Pooling layers have no weights and are not counted. It prints each backbone layer with its pretrained status and `trainable` flag.

Expected trainable parameters after unfreezing: 9,441,284 (four 512-channel convolutions plus the 2,052-parameter head).

Train from the head-only checkpoint with a smaller learning rate:

```bash
python -m src.train_vgg_finetune
```

`main(epochs, learning_rate, init_path, run_dir)` in `src/train_vgg_finetune.py` loads `init_path`, unfreezes the layers, recompiles, trains, and returns the Keras history. Defaults: 10 epochs, Adam `1e-5`, init `experiments/vgg16_head_only/model.keras`, output `experiments/vgg16_finetune/` (`model.keras` = best epoch by validation loss, `history.json`).

Both stages use 10 epochs, but fine-tune starts from the best head-only checkpoint, so its total training is longer. Differences of about 0.2% on the 592 validation images are within run-to-run noise.

Run it on Colab with `notebooks/03_vgg16_finetune.ipynb`. It reads the head-only checkpoint from `MyDrive/Projects/animal-classification/vgg16_head_only/`, so run notebook 02 first.

### Control: head-only for 10 more epochs

Fine-tune has 10 more epochs than head-only. To check how much of the gain comes from the extra epochs, `src/train_vgg_continue.py` continues the best head-only checkpoint for 10 epochs with the backbone still frozen (Adam `1e-3`, output `experiments/vgg16_head_only_extra/`). `notebooks/02b_vgg16_head_only_extra.ipynb` compares head-only, control, and fine-tune on the validation split. Run it after notebooks 02 and 03.

## Results so far (validation split)

Colab GPU runs; each checkpoint is the epoch with the lowest validation loss. Full curves, reports, and confusion matrices are in the executed notebooks.

| Model | Epochs run | Best epoch | Val accuracy | Val loss | Notebook |
|---|---:|---:|---:|---:|---|
| Custom CNN baseline | 80 | 73 | 0.819 | 0.496 | `01_baseline_cnn.ipynb` |
| VGG16 head-only (frozen backbone) | 10 | 8 | 0.985 | 0.0626 | `02_vgg16_head_only.ipynb` |
| VGG16 head-only +10 epochs (control) | 10 (from head-only) | 7 | 0.981 | 0.0515 | `02b_vgg16_head_only_extra.ipynb` |
| VGG16 fine-tune (last 4 `Conv2D`) | 10 (from head-only) | 10 | 0.992 | 0.0326 | `03_vgg16_finetune.ipynb` |

- Baseline: 107 of 592 wrong. Zebra is easy (F1 0.969); buffalo, elephant, and rhino are confused with each other (F1 0.73–0.83).
- Head-only: 9 of 592 wrong.
- Control: 11 of 592 wrong. Extra epochs with a frozen backbone did not improve accuracy.
- Fine-tune: 5 of 592 wrong. The gap to head-only and the control is 4 to 6 images from one run per model; the test split did not confirm it (see Test results). The control uses learning rate `1e-3` and fine-tune `1e-5`, so the learning rate is not isolated.
- Choosing the epoch by validation accuracy instead of validation loss changes the baseline by 3 images and the control by 2, and does not change the order of the models.
- Differences of about 0.2% on 592 images (1 image) are within noise. These are validation numbers.

## Test results

`notebooks/04_compare_test.ipynb` evaluated the three best checkpoints once on the test split (baseline with `scale=True`, VGG with `scale=False`). Result files (`results_test.json`, `paired_test.json`, confusion matrices, and error examples) are written to `experiments/compare_test/` and copied to Drive; the committed notebook outputs are the record in the repository.

| Model | Best epoch | Test accuracy | Macro F1 | Wrong of 592 |
|---|---:|---:|---:|---:|
| Custom CNN baseline | 73 | 0.7855 | 0.7863 | 127 |
| VGG16 head-only | 8 | 0.9814 | 0.9815 | 11 |
| VGG16 fine-tune | 10 | 0.9848 | 0.9848 | 9 |

- Both VGG16 models are far better than the baseline (paired exact McNemar test, p < 0.0001).
- Fine-tune and head-only are not distinguishable: they differ on 8 images (fine-tune right on 5, head-only right on 3), p = 0.73. The validation gap of 4 images became 2 on the test split, so the benefit of unfreezing the last 4 `Conv2D` layers is not established here. Frozen ImageNet features are already close to sufficient for these four classes.
- Validation numbers were optimistic because the epoch was chosen on validation, most of all for the baseline (validation 0.819, test 0.786).
- Baseline errors spread over buffalo, elephant, and rhino (for example elephant predicted as buffalo 26 times); zebra is easy (F1 0.958). Fine-tune has 9 errors; the examples show small animals far from the camera, several animals in one image, and unusual poses or crops.

## Evaluation and figures

`src/evaluate.py` holds the plotting and metric helpers used by the notebooks:

- `plot_history(history, save_path)`: train/val accuracy and loss per epoch, with a dashed line at the best epoch
- `predict_split(model, split_name, scale)`: predictions for a whole split in split order
- `plot_confusion_matrix(y_true, y_pred, class_names, save_path)`: confusion matrix heatmap
- `report_text(y_true, y_pred, class_names)`: per-class precision, recall, and F1
- `summarize(y_true, y_pred)`: accuracy, macro F1, and the number of wrong images
- `compare_paired(y_true, pred_a, pred_b)`: images only one model gets right, with an exact McNemar p-value
- `plot_errors(split_name, y_true, y_pred, class_names, max_images, save_path)`: misclassified images with true and predicted labels

The notebooks (01, 02, and 03) write these files next to the checkpoint:

- `history.png`
- `confusion_matrix_val.png`
- `report_val.txt`

The baseline notebook calls `predict_split(..., scale=True)`; the VGG notebooks use `scale=False`.

Use the validation split while tuning. The test split was used once, in notebook 04, for the final comparison; do not tune on it.

## Local and Colab workflow

Code is edited and smoke-tested locally. Heavy training runs on Colab GPU. Both use the same `src/` code; notebooks only set up paths and call it.

1. Zip the images: `cd data && zip -r raw.zip raw -x "raw/README.md" "raw/*/.gitkeep"` (zip files are git-ignored).
2. Upload `raw.zip` to Google Drive at `MyDrive/Projects/animal-classification/raw.zip`.
3. Push the repository to GitHub (public, so `git clone` works without login).
4. In Colab, open a notebook from GitHub, set the runtime to GPU, and run all cells. Order: `01_baseline_cnn.ipynb` and `02_vgg16_head_only.ipynb` are independent; `03_vgg16_finetune.ipynb` needs the head-only checkpoint from 02.

The first cell detects Colab, clones or pulls the repository, extracts the zip to `/content/data`, and sets `ANIMAL_DATA_ROOT`. The notebook then trains, plots the curves, reports validation metrics, and copies the run folder back to `MyDrive/Projects/animal-classification/`.

Locally, the same notebook runs from the repository root with no changes.

### Keeping run results

After a Colab run, save the executed notebook with its outputs so the figures and numbers stay tied to the code that produced them:

- In Colab: *File → Save a copy in GitHub*, or *File → Download → Download .ipynb* and place it in `notebooks/`.
- Commit the notebook with outputs. Checkpoints stay out of git.
- Run folders stay in Drive. Copy a run's PNG and text files to `docs/public/figures/` if they are needed in the repository.

Drive layout after the runs so far:

```text
MyDrive/Projects/animal-classification/
├── raw.zip
├── baseline_cnn/        # model.keras, history.json, history.png, confusion_matrix_val.png, report_val.txt
├── vgg16_head_only/     # same files
├── vgg16_head_only_extra/  # same files
├── vgg16_finetune/      # same files
└── compare_test/        # results_test.json, paired_test.json, confusion matrices, error examples
```

### Continuing on another machine

1. Clone the repository, create the venv, and install `requirements.txt` (see Requirements). `data/splits/split_seed42.json` is in git.
2. For Colab work, nothing else is needed: the notebooks clone the repository and read `raw.zip` and checkpoints from Drive.
3. For local work (smoke tests, demo), download the needed `model.keras` files from Drive into `experiments/<run>/model.keras`. Checkpoints are not in git. For raw images, unzip `raw.zip` into `data/` so that `data/raw/<class>/` exists.
4. Read `AGENTS.md` for rules and the next step.

## Split snapshot

After duplicate removal, 3951 images remain.

| Split | Count |
|-------|------:|
| train | 2767 |
| val | 592 |
| test | 592 |

The same split is intended for every later experiment. Test data is not used for tuning.

## Next work

1. Build the demo with the fine-tune model (two interfaces, for example an API and a web page).

## Notes

- Do not commit `data/raw/` images, `.venv/`, or model checkpoints.
- Keep `docs/internal/` local.
