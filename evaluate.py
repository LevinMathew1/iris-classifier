"""Evaluate a saved Iris classifier and print a detailed report."""

import argparse
import json
import pickle

import numpy as np
from sklearn.datasets import load_iris
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split


def load_artifacts(model_path: str = "models/model.pkl",
                   scaler_path: str = "models/scaler.pkl",
                   metadata_path: str = "models/metadata.json"):
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
    with open(metadata_path) as f:
        metadata = json.load(f)
    return model, scaler, metadata


def evaluate(model_path: str = "models/model.pkl",
             scaler_path: str = "models/scaler.pkl",
             metadata_path: str = "models/metadata.json",
             plot: bool = False) -> None:
    model, scaler, metadata = load_artifacts(model_path, scaler_path, metadata_path)

    iris = load_iris()
    X, y = iris.data, iris.target
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=metadata["test_size"], random_state=42, stratify=y
    )
    X_test_scaled = scaler.transform(X_test)

    y_pred = model.predict(X_test_scaled)
    target_names = metadata["target_names"]

    print("=" * 50)
    print(f"Model: {metadata['model_name']}")
    print("=" * 50)
    print(classification_report(y_test, y_pred, target_names=target_names))

    cm = confusion_matrix(y_test, y_pred)
    print("Confusion matrix:")
    print(cm)

    if plot:
        import matplotlib.pyplot as plt

        disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                      display_labels=target_names)
        disp.plot(colorbar=False)
        plt.title(f"Confusion Matrix — {metadata['model_name']}")
        plt.tight_layout()
        plt.savefig("confusion_matrix.png", dpi=150)
        print("Saved confusion_matrix.png")
        plt.show()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a saved Iris classifier")
    parser.add_argument("--model", default="models/model.pkl",
                        help="Path to saved model pickle (default: models/model.pkl)")
    parser.add_argument("--scaler", default="models/scaler.pkl",
                        help="Path to saved scaler pickle (default: models/scaler.pkl)")
    parser.add_argument("--metadata", default="models/metadata.json",
                        help="Path to metadata JSON (default: models/metadata.json)")
    parser.add_argument("--plot", action="store_true",
                        help="Save and display a confusion matrix plot")
    args = parser.parse_args()
    evaluate(model_path=args.model, scaler_path=args.scaler,
             metadata_path=args.metadata, plot=args.plot)
