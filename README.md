# Auto Encoder

A PyTorch convolutional autoencoder for anomaly detection.

## Project layout

- `src/auto_encoder/` - reusable model, dataset, training, and inference code
- `notebooks/` - original exploratory notebook
- `data/` - place training and test `.npy` files here
- `tests/` - model and dataset tests

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

## Data

Place NumPy arrays in `data/`:

- `data/train.npy`
- `data/test.npy`

Each array should contain images shaped `(count, height, width, 3)` with pixel values in
the range `[0, 255]`.

## Train

```bash
python -m auto_encoder.train \
  --train-data data/train.npy \
  --epochs 15 \
  --batch-size 1000 \
  --learning-rate 0.001 \
  --output-dir checkpoints
```

## Predict

```bash
python -m auto_encoder.infer \
  --test-data data/test.npy \
  --checkpoint checkpoints/last_model.pt \
  --output predictions.csv
```

The output CSV contains a reconstruction-error anomaly score for each test image.
