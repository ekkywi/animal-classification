import json
from pathlib import Path

import tensorflow as tf
from tensorflow import keras

from src.data_loader import DATA_ROOT, IMAGE_SIZE, load_split
from src.model_cnn import build_cnn

RUN_DIR = Path("experiments/baseline_cnn")
EPOCHS = 30
BATCH_SIZE = 16
LEARNING_RATE = 1e-3
SEED = 42


def load_one(path, label, scale: bool = True):
    image = tf.io.read_file(path)
    image = tf.io.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, [IMAGE_SIZE, IMAGE_SIZE])
    image = tf.cast(image, tf.float32)
    if scale:
        image = image / 255.0
    return image, label


def make_dataset(split_name: str, shuffle: bool, scale: bool = True) -> tf.data.Dataset:
    payload = load_split()
    items = payload["splits"][split_name]
    paths = [str((DATA_ROOT / item["path"]).resolve()) for item in items]
    labels = [item["label"] for item in items]

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(paths), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(
        lambda p, l: load_one(p, l, scale),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
    return ds


def main(
    epochs: int = EPOCHS,
    learning_rate: float = LEARNING_RATE,
    run_dir: Path = RUN_DIR,
) -> keras.callbacks.History:
    train_ds = make_dataset("train", shuffle=True)
    val_ds = make_dataset("val", shuffle=False)

    model = build_cnn()
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    run_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = keras.callbacks.ModelCheckpoint(
        run_dir / "model.keras",
        monitor="val_loss",
        save_best_only=True,
    )

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=[checkpoint],
        verbose=1,
    )

    (run_dir / "history.json").write_text(
        json.dumps(history.history, indent=2), encoding="utf-8"
    )
    val_loss = history.history["val_loss"]
    best = val_loss.index(min(val_loss))
    print("checkpoint terbaik:", run_dir / "model.keras")
    print("epoch terbaik:", best + 1)
    print("val loss terbaik:", val_loss[best])
    print("val acc terbaik:", history.history["val_accuracy"][best])
    return history


if __name__ == "__main__":
    main()