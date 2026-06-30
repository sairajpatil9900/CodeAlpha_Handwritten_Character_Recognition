"""
main.py
-------
Convenience entry point that runs the full pipeline end-to-end:
    1. Train the CNN (skips training if a saved model already exists).
    2. Run predictions + visualisation on random test images.

For finer control, use `src/train.py` and `src/predict.py` directly.

Usage
-----
    python main.py                  # train (if needed) + demo predictions
    python main.py --force_train    # retrain even if a model already exists
    python main.py --image my_digit.png   # also predict a custom image
"""

import argparse
import os

from src import config


def main():
    parser = argparse.ArgumentParser(description="Handwritten Character Recognition Pipeline")
    parser.add_argument("--force_train", action="store_true",
                         help="Retrain the model even if a saved model already exists")
    parser.add_argument("--image", type=str, default=None,
                         help="Path to a custom handwritten image to classify")
    args = parser.parse_args()

    model_exists = os.path.exists(config.MODEL_PATH)

    if args.force_train or not model_exists:
        print("Training model (this can take a few minutes)...\n")
        from src.train import main as train_main
        train_main()
    else:
        print(f"Found existing trained model at {config.MODEL_PATH}. "
              f"Skipping training (use --force_train to retrain).\n")

    from src.predict import load_trained_model, predict_on_test_samples, predict_custom_image

    model = load_trained_model()
    predict_on_test_samples(model, num_samples=16, seed=42)

    if args.image:
        predict_custom_image(model, args.image)


if __name__ == "__main__":
    main()
