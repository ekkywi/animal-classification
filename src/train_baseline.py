from pathlib import Path

import tensorflow as tf
from tensorflow import keras

from src.data_loader import DATA_ROOT, IMAGE_SIZE, load_split
from src.model_cnn import build_cnn

RUN_DIR = Path("experiments/baseline_cnn")
EPOCHS = 5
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


def main() -> None:
    train_ds = make_dataset("train", shuffle=True)
    val_ds = make_dataset("val", shuffle=False)

    model = build_cnn()
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    RUN_DIR.mkdir(parents=True, exist_ok=True)

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        verbose=1,
    )

    model.save(RUN_DIR / "model.keras")
    print("saved:", RUN_DIR / "model.keras")
    print("last train acc:", history.history["accuracy"][-1])
    print("last val acc:", history.history["val_accuracy"][-1])


if __name__ == "__main__":
    main()