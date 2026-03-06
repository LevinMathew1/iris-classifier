"""Train a classifier on the Iris dataset and save the model."""

import argparse
import json
import os
import pickle

import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

MODELS = {
    "random_forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "logistic_regression": LogisticRegression(max_iter=200, random_state=42),
    "svm": SVC(kernel="rbf", probability=True, random_state=42),
}

os.makedirs("models", exist_ok=True)


def train(model_name: str = "random_forest", test_size: float = 0.2) -> None:
    iris = load_iris()
    X, y = iris.data, iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = MODELS[model_name]
    model.fit(X_train_scaled, y_train)

    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5)
    train_acc = model.score(X_train_scaled, y_train)
    test_acc = model.score(X_test_scaled, y_test)

    print(f"Model          : {model_name}")
    print(f"CV accuracy    : {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")
    print(f"Train accuracy : {train_acc:.4f}")
    print(f"Test accuracy  : {test_acc:.4f}")

    # Persist artifacts
    with open("models/model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open("models/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    metadata = {
        "model_name": model_name,
        "feature_names": iris.feature_names,
        "target_names": list(iris.target_names),
        "test_size": test_size,
        "cv_mean": float(cv_scores.mean()),
        "cv_std": float(cv_scores.std()),
        "train_accuracy": float(train_acc),
        "test_accuracy": float(test_acc),
    }
    with open("models/metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print("Artifacts saved to models/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train an Iris classifier")
    parser.add_argument(
        "--model",
        choices=list(MODELS.keys()),
        default="random_forest",
        help="Model architecture to train (default: random_forest)",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of data held out for testing (default: 0.2)",
    )
    args = parser.parse_args()
    train(model_name=args.model, test_size=args.test_size)
