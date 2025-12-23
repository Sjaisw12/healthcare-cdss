import pandas as pd
import joblib
from pathlib import Path

from src.explainability.realtime_explain import explain_prediction

# -----------------------------
# Paths
# -----------------------------
MODEL_PATH = Path("models/heart_model.pkl")
SCALER_PATH = Path("models/scaler.pkl")

# -----------------------------
# Load artifacts
# -----------------------------
def load_artifacts():
    bundle = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    return (
        bundle["model"],
        bundle["threshold"],
        bundle["features"],
        scaler
    )

# -----------------------------
# Risk stratification
# -----------------------------
def stratify_risk(prob: float, threshold: float):
    if prob < threshold:
        return "LOW"
    elif prob < min(threshold + 0.25, 1.0):
        return "MODERATE"
    else:
        return "HIGH"

# -----------------------------
# Predict (normalized input)
# -----------------------------
def predict_normalized(input_data: dict):
    """
    Expects input ALREADY normalized using the same scaler.
    """
    model, threshold, feature_names, _ = load_artifacts()

    df = pd.DataFrame([input_data], columns=feature_names)

    prob = model.predict_proba(df)[0, 1]
    prob = float(min(max(prob, 0.001), 0.999))

    return {
        "risk_probability": round(prob, 3),
        "risk_level": stratify_risk(prob)
    }

# -----------------------------
# Predict (raw clinical input)
# -----------------------------
def predict_raw(input_dict: dict):
    model, threshold, feature_names, scaler = load_artifacts()

    # 1️⃣ Build raw DataFrame in correct feature order
    X_raw = pd.DataFrame([input_dict], columns=feature_names)

    # 2️⃣ Scale (MODEL SPACE)
    X_scaled = pd.DataFrame(
        scaler.transform(X_raw),
        columns=feature_names
    )

    # 3️⃣ Predict probability
    prob = model.predict_proba(X_scaled)[0][1]
    prob = float(min(max(prob, 0.001), 0.999))

    # 4️⃣ Risk level
    risk_level = stratify_risk(prob, threshold)

    # 5️⃣ Explain (SHAP in scaled space)
    explanations = explain_prediction(X_scaled)

    # 6️⃣ API-safe response
    return {
        "risk_probability": round(prob, 3),
        "risk_level": risk_level,
        "top_risk_factors": explanations
    }
