# ML Project 1 – FashionMNIST CNN Classifier

A two-script pipeline that cleans image data and trains/evaluates a CNN classifier on the FashionMNIST dataset.

## Project Structure

```
.
├── convert_data.py       # Data loading, correction, and export
├── cnn.py                # Model training and evaluation
├── cnn.weights.h5        # Saved model weights (generated after training)
├── cm/                   # Confusion matrix outputs
│   ├── confusion_matrix_train.png
│   └── confusion_matrix_test.png
└── README.md
```

## Requirements

- Python 3.8+
- TensorFlow / Keras
- NumPy
- Pillow (PIL)
- Matplotlib

Install dependencies:

```bash
pip install tensorflow numpy pillow matplotlib
```

## Data

Download and decompress the datasets:

```bash
# Training data (may contain corruptions)
wget www.gepperth.net/alexander/downloads/data1.zip
unzip data1.zip

# Clean test data
wget www.gepperth.net/alexander/downloads/data2.zip
unzip data2.zip
```

Labels are encoded in the image file names.

## Usage

### Step 1 – Convert images to NumPy arrays

```bash
python3 convert_data.py <image_dir> <W> <H> <C> <output.npz> <correct: 0|1>
```

| Argument | Description |
|---|---|
| `image_dir` | Path to folder containing PNG images |
| `W H C` | Target width, height, channels (e.g. `28 28 1`) |
| `output.npz` | Output file name |
| `correct` | `1` = detect and fix corruptions, `0` = load as-is |

Examples:

```bash
# Corrected training data
python3 convert_data.py fashion_mnist/ 28 28 1 train.npz 1

# Raw test data (no correction)
python3 convert_data.py fm_test/ 28 28 1 test.npz 0
```

### Step 2 – Train or evaluate the CNN

```bash
python3 cnn.py <data.npz> <train|test>
```

| Mode | Behaviour |
|---|---|
| `train` | 80/20 split → trains CNN → saves weights → saves confusion matrix to `cm/` |
| `test` | Loads saved weights → evaluates on full dataset → saves confusion matrix to `cm/` |

Examples:

```bash
# Train
python3 cnn.py train.npz train

# Evaluate on clean test data
python3 cnn.py test.npz test
```

## Model Architecture

LeNet5-inspired CNN:

```
Conv2D(32, 3x3, relu) → MaxPool → Dropout(0.25)
Conv2D(64, 3x3, relu) → MaxPool → Dropout(0.25)
Flatten
Dense(128, relu) → Dropout(0.5)
Dense(num_classes, softmax)
```

Optimizer: Adam (lr=0.001), Loss: Categorical Cross-Entropy

## Experimental Conditions

| Condition | Train data | Test data |
|---|---|---|
| c_train:clean, c_test:clean | Corrected | Clean |
| c_train:clean, c_test:corrupted | Corrected | Corrupted |
| c_train:corrupted, c_test:clean | Raw | Clean |
| c_train:corrupted, c_test:corrupted | Raw | Corrupted |

Expected accuracy on clean data: **≥ 88%**

## Notes

- Oversampling is applied during data correction to balance class distributions.
- Confusion matrices are saved to the `cm/` folder after each run.
