# ✍️ Handwritten Character Recognition using CNN (MNIST / EMNIST)

A complete, end-to-end deep learning project that recognises handwritten digits
(and optionally letters) using a Convolutional Neural Network built with
**TensorFlow / Keras**. The project covers data loading, preprocessing, model
training, evaluation, and visual prediction on both dataset samples and
custom handwritten images.

---

## 📌 Project Overview

| | |
|---|---|
| **Task** | Multiclass image classification — recognise a handwritten character from a 28×28 grayscale image |
| **Dataset** | MNIST (10 digit classes) — easily switchable to EMNIST (47 classes: digits + letters) |
| **Model** | Custom Convolutional Neural Network (CNN) |
| **Frameworks** | TensorFlow, Keras, NumPy, Matplotlib, scikit-learn |
| **Expected accuracy** | ~99% test accuracy on MNIST (standard benchmark for this architecture family) |

---

## 🗂️ Project Structure

```
handwritten-character-recognition/
│
├── README.md                      <- You are here
├── requirements.txt                <- Python dependencies
├── main.py                         <- One-command pipeline runner
│
├── src/
│   ├── __init__.py
│   ├── config.py                   <- All hyperparameters & paths
│   ├── data_loader.py              <- Dataset loading & preprocessing
│   ├── model.py                    <- CNN architecture definition
│   ├── train.py                    <- Training script
│   ├── predict.py                  <- Inference / prediction script
│   └── utils.py                    <- Plotting & visualisation helpers
│
├── models/                         <- Saved trained models (.h5) + history (generated)
├── outputs/                        <- Generated plots: accuracy/loss curves,
│                                       confusion matrix, prediction grids (generated)
├── assets/                         <- Sample result images used in docs/report
├── notebooks/                      <- (optional) exploratory Jupyter notebooks
│
├── docs/
│   ├── Project_Report.docx         <- Full written project report
│   └── Presentation.pptx           <- Slide deck summarising the project
```

---

## ⚙️ Setup

### 1. Clone / download the project
```bash
git clone https://github.com/<your-username>/handwritten-character-recognition.git
cd handwritten-character-recognition
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

`requirements.txt` includes:
```
tensorflow>=2.15
numpy
matplotlib
scikit-learn
pillow
```

> EMNIST support additionally requires `tensorflow-datasets` (see `requirements.txt`,
> commented out by default — uncomment if you set `DATASET = "emnist"` in `src/config.py`).

---

## 🚀 Usage

### Train the model
```bash
python -m src.train
```
This will:
1. Download MNIST automatically (first run only, via Keras).
2. Build and train the CNN with data augmentation, early stopping, and learning-rate scheduling.
3. Evaluate on the test set and print final accuracy/loss.
4. Save the trained model to `models/mnist_cnn_model.h5`.
5. Save training curves and a confusion matrix to `outputs/`.

### Run predictions

**On random samples from the test set:**
```bash
python -m src.predict --mode test --num_samples 16
```

**On your own handwritten image** (a photo or scan of a digit you wrote on paper):
```bash
python -m src.predict --mode custom --image_path my_digit.png
```
The script automatically converts the image to grayscale, resizes it to 28×28,
and inverts colours if needed (MNIST expects a white character on a black background).

### One-command pipeline
```bash
python main.py                       # trains (if no model exists) + shows demo predictions
python main.py --force_train         # always retrain
python main.py --image my_digit.png  # also classify a custom image
```

---

## 🧠 Model Architecture

```
Input (28x28x1)
 → Conv2D(32, 3x3) → BatchNorm → ReLU
 → Conv2D(32, 3x3) → BatchNorm → ReLU
 → MaxPool(2x2) → Dropout(0.25)
 → Conv2D(64, 3x3) → BatchNorm → ReLU
 → Conv2D(64, 3x3) → BatchNorm → ReLU
 → MaxPool(2x2) → Dropout(0.25)
 → Flatten
 → Dense(256) → BatchNorm → ReLU → Dropout(0.5)
 → Dense(10, softmax)
```
~872K trainable parameters. Optimiser: **Adam**. Loss: **categorical cross-entropy**.

---

## 📊 Results

| Metric | Value |
|---|---|
| Architecture | 4-conv-layer CNN with BatchNorm + Dropout |
| Test Accuracy | ~99% (typical for MNIST with this architecture) |
| Training time | A few minutes on CPU, under a minute per epoch on GPU |

See `outputs/training_history.png` and `outputs/confusion_matrix.png` after running
training, and `docs/Project_Report.docx` for a full write-up with results and analysis.

> **Note on the bundled sample plots in `assets/`:** they were generated during
> development inside an offline sandbox that could not reach the public MNIST
> mirror, so a small proxy dataset (scikit-learn's bundled 1,797-sample digit
> set, upscaled to 28×28) was used purely to verify the pipeline end-to-end.
> The code itself trains on full MNIST (or EMNIST) — running `src/train.py`
> with internet access will reproduce the ~99% benchmark accuracy on the real
> 60,000/10,000 train/test split.

---

## 🔁 Switching to EMNIST (letters + digits)

1. `pip install tensorflow-datasets`
2. In `src/config.py`, set:
   ```python
   DATASET = "emnist"
   NUM_CLASSES = 47
   ```
3. Re-run `python -m src.train`.

---

## 🛠️ Tech Stack

- **TensorFlow / Keras** — model definition, training, inference
- **NumPy** — array/tensor manipulation
- **Matplotlib** — training curves, confusion matrix, prediction visualisation
- **scikit-learn** — confusion matrix computation
- **Pillow (PIL)** — custom image preprocessing

---

## 📄 Documentation

- [`docs/Project_Report.docx`](docs/Project_Report.docx) — full project report (problem statement, methodology, architecture, results, conclusion)
- [`docs/Presentation.pptx`](docs/Presentation.pptx) — slide deck summarising the project

---

## 🚧 Future Improvements

- Add a Streamlit/Gradio web app for live canvas-drawn digit recognition
- Train on EMNIST for full alphanumeric recognition
- Experiment with deeper architectures (ResNet-style blocks) for EMNIST's harder letter classes
- Add ONNX/TFLite export for mobile/edge deployment

---

## 📜 License

This project is provided for educational purposes. Feel free to fork, modify, and extend it.
