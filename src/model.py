"""
model.py
--------
Defines the Convolutional Neural Network architecture used to recognise
handwritten characters (MNIST digits or EMNIST letters/digits).

Architecture
------------
INPUT (28x28x1)
  -> Conv2D(32, 3x3) -> BatchNorm -> ReLU
  -> Conv2D(32, 3x3) -> BatchNorm -> ReLU
  -> MaxPool(2x2) -> Dropout(0.25)
  -> Conv2D(64, 3x3) -> BatchNorm -> ReLU
  -> Conv2D(64, 3x3) -> BatchNorm -> ReLU
  -> MaxPool(2x2) -> Dropout(0.25)
  -> Flatten
  -> Dense(256) -> BatchNorm -> ReLU -> Dropout(0.5)
  -> Dense(NUM_CLASSES, softmax)
"""

from tensorflow.keras import layers, models, optimizers

from . import config


def build_cnn_model(input_shape=None, num_classes=None, learning_rate=None):
    """
    Builds and compiles the CNN.

    Parameters
    ----------
    input_shape : tuple, optional   defaults to (28, 28, 1)
    num_classes : int, optional     defaults to config.NUM_CLASSES
    learning_rate : float, optional defaults to config.LEARNING_RATE

    Returns
    -------
    keras.Model : compiled model, ready for .fit()
    """
    input_shape = input_shape or (config.IMG_HEIGHT, config.IMG_WIDTH, config.IMG_CHANNELS)
    num_classes = num_classes or config.NUM_CLASSES
    learning_rate = learning_rate or config.LEARNING_RATE

    model = models.Sequential(name="HandwrittenCharCNN")

    # --- Convolutional Block 1 ---
    model.add(layers.Conv2D(32, (3, 3), padding="same", input_shape=input_shape))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))

    model.add(layers.Conv2D(32, (3, 3), padding="same"))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))

    model.add(layers.MaxPooling2D(pool_size=(2, 2)))
    model.add(layers.Dropout(0.25))

    # --- Convolutional Block 2 ---
    model.add(layers.Conv2D(64, (3, 3), padding="same"))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))

    model.add(layers.Conv2D(64, (3, 3), padding="same"))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))

    model.add(layers.MaxPooling2D(pool_size=(2, 2)))
    model.add(layers.Dropout(0.25))

    # --- Fully Connected Head ---
    model.add(layers.Flatten())
    model.add(layers.Dense(256))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.Dropout(0.5))

    model.add(layers.Dense(num_classes, activation="softmax"))

    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


if __name__ == "__main__":
    # Quick sanity check: print the model summary when run directly.
    m = build_cnn_model()
    m.summary()
