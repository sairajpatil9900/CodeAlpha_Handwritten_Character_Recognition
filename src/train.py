"""
train.py
--------
End-to-end training script for the Handwritten Character Recognition CNN.

Usage
-----
    python -m src.train

What it does
------------
1. Loads and pre-processes the dataset (MNIST by default, see config.py).
2. Builds the CNN defined in model.py.
3. Trains it with data augmentation, early stopping, and LR scheduling.
4. Evaluates on the held-out test set.
5. Saves the trained model (.h5) and training-history plots to disk.
"""

import json
import time

import numpy as np
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from src import config
from src.data_loader import load_and_prepare, get_class_names
from src.model import build_cnn_model
from src.utils import plot_training_history, plot_confusion_matrix


def get_callbacks():
    """Returns the list of Keras callbacks used during training."""
    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True,
        verbose=1,
    )

    checkpoint = ModelCheckpoint(
        filepath=config.MODEL_PATH,
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1,
    )

    reduce_lr = ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-6,
        verbose=1,
    )

    return [early_stop, checkpoint, reduce_lr]


def main():
    tf.random.set_seed(config.RANDOM_SEED)
    np.random.seed(config.RANDOM_SEED)

    print("=" * 60)
    print("Handwritten Character Recognition - Training")
    print("=" * 60)

    # 1. Data
    (x_train, y_train), (x_test, y_test), _ = load_and_prepare()
    class_names = get_class_names()

    # Carve out a validation split from the training set.
    val_size = int(len(x_train) * config.VALIDATION_SPLIT)
    x_val, y_val = x_train[:val_size], y_train[:val_size]
    x_train_fit, y_train_fit = x_train[val_size:], y_train[val_size:]

    # 2. Light data augmentation -> improves generalisation on handwriting
    #    variability (slants, thickness, shifts) without distorting digits
    #    beyond recognition.
    augmenter = ImageDataGenerator(
        rotation_range=10,
        width_shift_range=0.08,
        height_shift_range=0.08,
        zoom_range=0.08,
        shear_range=0.05,
    )
    augmenter.fit(x_train_fit)
    train_generator = augmenter.flow(
        x_train_fit, y_train_fit, batch_size=config.BATCH_SIZE
    )

    # 3. Model
    model = build_cnn_model()
    model.summary()

    # 4. Train
    start = time.time()
    history = model.fit(
        train_generator,
        steps_per_epoch=len(x_train_fit) // config.BATCH_SIZE,
        epochs=config.EPOCHS,
        validation_data=(x_val, y_val),
        callbacks=get_callbacks(),
        verbose=2,
    )
    elapsed = time.time() - start
    print(f"\nTraining completed in {elapsed/60:.1f} minutes.")

    # 5. Evaluate on test set
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"\nTest Accuracy: {test_acc*100:.2f}%")
    print(f"Test Loss:     {test_loss:.4f}")

    # 6. Persist model + history
    model.save(config.MODEL_PATH)
    print(f"Model saved -> {config.MODEL_PATH}")

    with open(config.HISTORY_PATH, "w") as f:
        json.dump(history.history, f)
    print(f"Training history saved -> {config.HISTORY_PATH}")

    # 7. Diagnostic plots
    plot_training_history(
        history, save_path=f"{config.OUTPUTS_DIR}/training_history.png"
    )

    y_pred_probs = model.predict(x_test)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = np.argmax(y_test, axis=1)

    plot_confusion_matrix(
        y_true, y_pred, class_names,
        save_path=f"{config.OUTPUTS_DIR}/confusion_matrix.png",
    )

    print("\nDone. Run `python -m src.predict` to test predictions interactively.")


if __name__ == "__main__":
    main()
