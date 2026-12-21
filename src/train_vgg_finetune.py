import json
from pathlib import Path

from tensorflow import keras

from src.model_vgg import unfreeze_last_conv_layers
from src.train_baseline import make_dataset

INIT_PATH = Path("experiments/vgg16_head_only/model.keras")
RUN_DIR = Path("experiments/vgg16_finetune")
EPOCHS = 10
LEARNING_RATE = 1e-5


def main(
    epochs: int = EPOCHS,
    learning_rate: float = LEARNING_RATE,
    init_path: Path = INIT_PATH,
    run_dir: Path = RUN_DIR,
) -> keras.callbacks.History:
    train_ds = make_dataset("train", shuffle=True, scale=False)
    val_ds = make_dataset("val", shuffle=False, scale=False)

    model = keras.models.load_model(init_path)
    model = unfreeze_last_conv_layers(model)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    print("parameter trainable:", sum(w.shape.num_elements() for w in model.trainable_weights))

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