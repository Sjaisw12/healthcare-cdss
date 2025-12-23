import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import joblib

from src.utils.metrics import (
    evaluate_model,
    compute_confusion_metrics
)

# -----------------------------
# Paths
# -----------------------------
DATA_PATH = Path("data/processed/heart_clean.csv")
MODEL_PATH = Path("models/heart_model.pkl")
SCALER_PATH = Path("models/scaler.pkl")

# -----------------------------
# Load Data
# -----------------------------
def load_data():
    print("Loading processed dataset...")
    df = pd.read_csv(DATA_PATH)
    X = df.drop("target", axis=1)
    y = df["target"]
    return X, y

# -----------------------------
# Train Model
# -----------------------------
def train_model(X_train, y_train):
    print("Training Logistic Regression model...")
    model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    solver="liblinear"
)

    model.fit(X_train, y_train)
    return model

# -----------------------------
# Threshold Optimization
# -----------------------------
def optimize_threshold(model, X_val, y_val):
    print("Optimizing decision threshold...")
    probs = model.predict_proba(X_val)[:, 1]

    best_threshold = 0.5
    best_recall = 0.0

    for threshold in np.arange(0.3, 0.61, 0.05):
        preds = (probs >= threshold).astype(int)
        metrics = compute_confusion_metrics(y_val, preds)

        if metrics["recall"] > best_recall:
            best_recall = metrics["recall"]
            best_threshold = threshold

    print(f"Best threshold: {best_threshold}")
    print(f"Best recall: {best_recall:.3f}")

    return best_threshold

# -----------------------------
# Save Artifacts (FIXED)
# -----------------------------
def save_artifacts(model, scaler, threshold, feature_names):
    MODEL_PATH.parent.mkdir(exist_ok=True)

    joblib.dump(
        {
            "model": model,
            "threshold": threshold,
            "features": feature_names
        },
        MODEL_PATH
    )

    joblib.dump(scaler, SCALER_PATH)

    print(f"Model saved to {MODEL_PATH}")
    print(f"Scaler saved to {SCALER_PATH}")

# -----------------------------
# Main Pipeline
# -----------------------------
def main():
    X, y = load_data()

    feature_names = X.columns.tolist()  # ✅ SINGLE SOURCE OF TRUTH

    # Scale
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=feature_names)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X_scaled, y, test_size=0.3, stratify=y, random_state=42
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
    )

    model = train_model(X_train, y_train)
    threshold = optimize_threshold(model, X_val, y_val)

    probs = model.predict_proba(X_test)[:, 1]
    results = evaluate_model(y_test, probs, threshold)

    print("\nEvaluation Results")
    print("------------------")
    print(f"ROC-AUC: {results['roc_auc']}")
    print(
        f"TP={results['TP']} | FP={results['FP']} | "
        f"FN={results['FN']} | TN={results['TN']}"
    )

    save_artifacts(model, scaler, threshold, feature_names)

if __name__ == "__main__":
    main()
