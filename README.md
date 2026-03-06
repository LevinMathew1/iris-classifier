# Iris Classifier

A scikit-learn ML project that trains and evaluates a classifier on the classic
[Iris dataset](https://scikit-learn.org/stable/datasets/toy_dataset.html#iris-dataset).
Three model architectures are supported: Random Forest, Logistic Regression, and SVM.

## Project structure

```
iris-classifier/
├── train.py          # Train a model and save artifacts to models/
├── evaluate.py       # Load saved artifacts and print a classification report
├── requirements.txt  # Python dependencies
└── models/           # Created at runtime — gitignored
    ├── model.pkl
    ├── scaler.pkl
    └── metadata.json
```

## Quickstart

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train the default model (Random Forest)
python train.py

# 4. Evaluate and print a classification report
python evaluate.py

# 5. (Optional) Save a confusion-matrix plot
python evaluate.py --plot
```

## Training options

| Flag | Default | Description |
|------|---------|-------------|
| `--model` | `random_forest` | Architecture: `random_forest`, `logistic_regression`, or `svm` |
| `--test-size` | `0.2` | Fraction of data held out for testing |

```bash
python train.py --model svm --test-size 0.25
```

## Evaluation options

| Flag | Default | Description |
|------|---------|-------------|
| `--model` | `models/model.pkl` | Path to saved model |
| `--scaler` | `models/scaler.pkl` | Path to saved scaler |
| `--metadata` | `models/metadata.json` | Path to metadata JSON |
| `--plot` | off | Save and display a confusion matrix plot |

## Results (Random Forest, default settings)

| Metric | Value |
|--------|-------|
| CV accuracy (5-fold) | ~0.975 |
| Test accuracy | ~0.967 |

## License

MIT
