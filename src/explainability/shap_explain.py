import pandas as pd
import shap
import joblib
import matplotlib.pyplot as plt
from pathlib import Path

# -----------------------------
# Paths
# -----------------------------
DATA_PATH = Path("data/processed/heart_clean.csv")
MODEL_PATH = Path("models/heart_model.pkl")
REPORTS_PATH = Path("reports")

# -----------------------------
# Load model & data
# -----------------------------
def load_assets():
    print("Loading model and data...")
    df = pd.read_csv(DATA_PATH)
    X = df.drop("target", axis=1)

    model_bundle = joblib.load(MODEL_PATH)
    model = model_bundle["model"]

    return X, model

# -----------------------------
# Global SHAP Explanation
# -----------------------------
def global_explanation(X, model):
    print("Generating global SHAP explanation...")
    explainer = shap.Explainer(model, X)
    shap_values = explainer(X)

    REPORTS_PATH.mkdir(exist_ok=True)

    plt.figure()
    shap.summary_plot(shap_values, X, show=False)
    plt.savefig(REPORTS_PATH / "shap_global_summary.png", bbox_inches="tight")
    plt.close()

# -----------------------------
# Local SHAP Explanation
# -----------------------------
def local_explanation(X, model):
    print("Generating local (patient-level) SHAP explanation...")
    explainer = shap.Explainer(model, X)

    # Take first patient as example
    patient = X.iloc[[0]]
    shap_values = explainer(patient)

    plt.figure()
    shap.plots.waterfall(shap_values[0], show=False)
    plt.savefig(REPORTS_PATH / "shap_patient_explanation.png", bbox_inches="tight")
    plt.close()

# -----------------------------
# Main
# -----------------------------
def main():
    X, model = load_assets()
    global_explanation(X, model)
    local_explanation(X, model)

    print("SHAP explainability completed.")
    print("Reports saved to /reports")

if __name__ == "__main__":
    main()
