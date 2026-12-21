import json
from pathlib import Path

from tensorflow import keras

from src.model_vgg import build_vgg16_head_only
from src.train_baseline import make_dataset

RUN_DIR = Path("experiments/vgg16_head_only")
EPOCHS = 5
LEARNING_RATE = 1e-3


def main(
    epochs: int = EPOCHS,
    learning_rate: float = LEARNING_RATE,
    run_dir: Path = RUN_DIR,
) -> keras.callbacks.History:
    train_ds = make_dataset("train", shuffle=True, scale=False)
    val_ds = make_dataset("val", shuffle=False, scale=False)

    model = build_vgg16_head_only()
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    run_dir.mkdir(parents=True, exist_ok=True)

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        verbose=1,
    )

    model.save(run_dir / "model.keras")
    (run_dir / "history.json").write_text(
        json.dumps(history.history, indent=2), encoding="utf-8"
    )
    print("saved:", run_dir / "model.keras")
    print("last train acc:", history.history["accuracy"][-1])
    print("last val acc:", history.history["val_accuracy"][-1])
    return history


if __name__ == "__main__":
    main()