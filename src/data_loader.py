"""
data_loader.py
--------------
Loads and pre-processes the MNIST (or EMNIST) dataset so it is ready to be
fed into the CNN defined in model.py.

Functions
---------
load_data()        -> (x_train, y_train), (x_test, y_test)
preprocess(x, y)    -> normalised images + one-hot labels
get_class_names()   -> human readable label list
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.utils import to_categorical

from . import config


def load_data():
    """
    Downloads (if necessary) and loads the raw dataset.

    Returns
    -------
    (x_train, y_train), (x_test, y_test) : tuple of numpy arrays
        Raw, un-normalised uint8 images and integer labels.
    """
    if config.DATASET == "mnist":
        (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

    elif config.DATASET == "emnist":
        # EMNIST is not bundled with Keras. We load it via the
        # `tensorflow-datasets` (tfds) package, which downloads the
        # "emnist/balanced" split (47 classes: digits + upper/lowercase
        # letters that aren't visually ambiguous).
        import tensorflow_datasets as tfds

        train_ds, test_ds = tfds.load(
            "emnist/balanced",
            split=["train", "test"],
            as_supervised=True,
            batch_size=-1,
        )
        x_train, y_train = tfds.as_numpy(train_ds)
        x_test, y_test = tfds.as_numpy(test_ds)

        # EMNIST images are stored transposed relative to MNIST conventions.
        x_train = np.transpose(x_train, (0, 2, 1, 3)).squeeze(-1)
        x_test = np.transpose(x_test, (0, 2, 1, 3)).squeeze(-1)

    else:
        raise ValueError(f"Unknown DATASET '{config.DATASET}' in config.py")

    return (x_train, y_train), (x_test, y_test)


def preprocess(x, y, num_classes=None):
    """
    Normalises pixel values to [0, 1], adds the channel dimension expected
    by the CNN, and one-hot encodes the integer labels.

    Parameters
    ----------
    x : np.ndarray  shape (N, H, W)
    y : np.ndarray  shape (N,)
    num_classes : int, optional (defaults to config.NUM_CLASSES)

    Returns
    -------
    x_processed : np.ndarray shape (N, H, W, 1), dtype float32
    y_processed : np.ndarray shape (N, num_classes), dtype float32 (one-hot)
    """
    num_classes = num_classes or config.NUM_CLASSES

    x_processed = x.astype("float32") / 255.0
    x_processed = np.expand_dims(x_processed, axis=-1)  # (N, H, W, 1)

    y_processed = to_categorical(y, num_classes=num_classes)

    return x_processed, y_processed


def get_class_names():
    """Returns a list mapping class index -> human readable character."""
    if config.DATASET == "mnist":
        return [str(i) for i in range(10)]
    return config.EMNIST_BALANCED_LABELS


def load_and_prepare():
    """
    Convenience wrapper: loads raw data and returns fully pre-processed
    train/test tensors, ready for model.fit() / model.evaluate().
    """
    (x_train_raw, y_train_raw), (x_test_raw, y_test_raw) = load_data()

    x_train, y_train = preprocess(x_train_raw, y_train_raw)
    x_test, y_test = preprocess(x_test_raw, y_test_raw)

    print(f"Dataset: {config.DATASET.upper()}")
    print(f"Training samples:   {x_train.shape[0]}")
    print(f"Test samples:       {x_test.shape[0]}")
    print(f"Image shape:        {x_train.shape[1:]}")
    print(f"Number of classes:  {y_train.shape[1]}")

    return (x_train, y_train), (x_test, y_test), (x_train_raw, x_test_raw)
