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


def unfreeze_last_conv_layers(model: keras.Model, num_layers: int = 4) -> keras.Model:
    base = model.get_layer("vgg16")

    for layer in base.layers:
        layer.trainable = False

    conv_layers = [layer for layer in base.layers if isinstance(layer, layers.Conv2D)]
    for layer in conv_layers[-num_layers:]:
        layer.trainable = True

    for layer in base.layers:
        print(f"{layer.name:20s} pretrained:imagenet trainable:{layer.trainable}")

    return model


if __name__ == "__main__":
    model = build_vgg16_head_only()
    model.summary()