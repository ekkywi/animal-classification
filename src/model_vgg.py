from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import VGG16

IMAGE_SIZE = 224
NUM_CLASSES = 4

def build_vgg16_head_only(
    image_size: int = IMAGE_SIZE, num_classes: int = NUM_CLASSES
) -> keras.Model:
    base = VGG16(
        weights="imagenet",
        include_top=False,
        input_shape=(image_size, image_size, 3)
    )
    base.trainable = False

    inputs = keras.Input(shape=(image_size, image_size, 3), name="image")
    x = keras.applications.vgg16.preprocess_input(inputs)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    return keras.Model(inputs, outputs, name="vgg16_head_only")


if __name__ == "__main__":
    model = build_vgg16_head_only()
    model.summary()