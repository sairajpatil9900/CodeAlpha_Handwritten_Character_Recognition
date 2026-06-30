"""
config.py
---------
Centralised configuration for the Handwritten Character Recognition project.
Keeping every hyperparameter and path in one place makes the pipeline easy
to tune and reproduce.
"""

import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

MODEL_PATH = os.path.join(MODELS_DIR, "mnist_cnn_model.h5")
HISTORY_PATH = os.path.join(MODELS_DIR, "training_history.json")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
# DATASET can be "mnist" (digits 0-9, 10 classes) or "emnist" (letters + digits)
DATASET = "mnist"

IMG_HEIGHT = 28
IMG_WIDTH = 28
IMG_CHANNELS = 1
NUM_CLASSES = 10  # 47 if using EMNIST "balanced" split

# EMNIST balanced label mapping (used only when DATASET == "emnist")
# 0-9 -> digits, 10-35 -> A-Z, 36-46 -> a,b,d,e,f,g,h,n,q,r,t
EMNIST_BALANCED_LABELS = list("0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt")

# ---------------------------------------------------------------------------
# Training hyperparameters
# ---------------------------------------------------------------------------
BATCH_SIZE = 128
EPOCHS = 15
VALIDATION_SPLIT = 0.1
LEARNING_RATE = 0.001
RANDOM_SEED = 42
