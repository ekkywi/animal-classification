from tensorflow import keras
from tensorflow.keras import layers

IMAGE_SIZE = 224
NUM_CLASSES = 4


def build_cnn(image_size: int = IMAGE_SIZE, num_classes: int = NUM_CLASSES) -> keras.Model:
    inputs = keras.Input(shape=(image_size, image_size, 3), name="image")

    x = layers.Conv2D(32, 3, padding="same", activation="relu")(inputs)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling2D()(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = keras.Model(inputs, outputs, name="custom_cnn")
    return model


if __name__ == "__main__":
    model = build_cnn()
    model.summary()