"""
predict.py
----------
Loads the trained CNN and runs predictions, either on:
  (a) random samples from the MNIST/EMNIST test set, or
  (b) a custom handwritten image file supplied by the user
      (e.g. a photo/scan of a digit written on paper).

Usage
-----
    # Show predictions for 16 random test-set images
    python -m src.predict --mode test --num_samples 16

    # Predict a single custom image
    python -m src.predict --mode custom --image_path path/to/digit.png
"""

import argparse
import os

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

from src import config
from src.data_loader import load_data, preprocess, get_class_names
from src.utils import plot_sample_predictions, plot_single_prediction


def load_trained_model():
    if not os.path.exists(config.MODEL_PATH):
        raise FileNotFoundError(
            f"No trained model found at {config.MODEL_PATH}. "
            f"Run `python -m src.train` first."
        )
    return tf.keras.models.load_model(config.MODEL_PATH)


def predict_on_test_samples(model, num_samples=16, seed=None):
    """
    Picks random images from the test set, predicts their class, and
    visualises the results in a grid (green = correct, red = incorrect).
    """
    rng = np.random.default_rng(seed)
    class_names = get_class_names()

    _, (x_test_raw, y_test_raw) = load_data()
    x_test, _ = preprocess(x_test_raw, y_test_raw)

    indices = rng.choice(len(x_test), size=num_samples, replace=False)
    images = x_test[indices]
    true_labels = y_test_raw[indices]

    probs = model.predict(images, verbose=0)
    pred_labels = np.argmax(probs, axis=1)

    accuracy = np.mean(pred_labels == true_labels)
    print(f"Sample accuracy on {num_samples} random test images: {accuracy*100:.1f}%")

    plot_sample_predictions(
        x_test_raw[indices], true_labels, pred_labels, class_names,
        num_samples=num_samples,
        save_path=f"{config.OUTPUTS_DIR}/sample_predictions.png",
    )


def preprocess_custom_image(image_path):
    """
    Loads an arbitrary image file (photo/scan of a handwritten character)
    and converts it into the 28x28 grayscale, normalised format the model
    expects. Handles the common case of a dark character on a light
    background by inverting colours when necessary (MNIST convention is
    a WHITE character on a BLACK background).
    """
    img = Image.open(image_path).convert("L")          # grayscale
    img = ImageOps.fit(img, (28, 28), Image.LANCZOS)     # resize, keep aspect

    img_array = np.array(img).astype("float32")

    # MNIST digits are light-on-dark. If the supplied image looks like
    # dark-ink-on-white-paper (mean pixel value is high/bright), invert it.
    if img_array.mean() > 127:
        img_array = 255.0 - img_array

    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=(0, -1))  # (1, 28, 28, 1)
    return img_array


def predict_custom_image(model, image_path):
    """Predicts the class of a single user-supplied handwritten image."""
    class_names = get_class_names()
    x = preprocess_custom_image(image_path)

    probs = model.predict(x, verbose=0)[0]
    pred_class = int(np.argmax(probs))
    confidence = float(probs[pred_class])

    print(f"Image:      {image_path}")
    print(f"Prediction: {class_names[pred_class]}")
    print(f"Confidence: {confidence*100:.2f}%")

    plot_single_prediction(
        x[0], pred_class, confidence, class_names, probabilities=probs,
        save_path=f"{config.OUTPUTS_DIR}/custom_prediction.png",
    )


def main():
    parser = argparse.ArgumentParser(description="Handwritten Character Recognition - Inference")
    parser.add_argument("--mode", choices=["test", "custom"], default="test",
                         help="'test' = sample from test set, 'custom' = predict your own image")
    parser.add_argument("--num_samples", type=int, default=16,
                         help="Number of random test images to display (mode=test)")
    parser.add_argument("--image_path", type=str, default=None,
                         help="Path to a handwritten image file (mode=custom)")
    parser.add_argument("--seed", type=int, default=None,
                         help="Random seed for reproducible sample selection")
    args = parser.parse_args()

    model = load_trained_model()

    if args.mode == "test":
        predict_on_test_samples(model, num_samples=args.num_samples, seed=args.seed)
    else:
        if not args.image_path:
            raise ValueError("--image_path is required when --mode=custom")
        predict_custom_image(model, args.image_path)


if __name__ == "__main__":
    main()
