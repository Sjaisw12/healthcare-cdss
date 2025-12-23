import shap
import joblib
import pandas as pd
from pathlib import Path

DATA_PATH = Path("data/processed/heart_clean.csv")
MODEL_PATH = Path("models/heart_model.pkl")
SCALER_PATH = Path("models/scaler.pkl")

# Load artifacts
_model_bundle = joblib.load(MODEL_PATH)
_model = _model_bundle["model"]
_feature_names = _model_bundle["features"]

_scaler = joblib.load(SCALER_PATH)

# Load & scale background data (CRITICAL)
_background_df = (
    pd.read_csv(DATA_PATH)
    .drop(columns=["target"])
    .sample(50, random_state=42)
)

_background_scaled = pd.DataFrame(
    _scaler.transform(_background_df),
    columns=_feature_names
)

# SHAP explainer on SCALED space
_explainer = shap.Explainer(_model, _background_scaled)

def explain_prediction(input_df: pd.DataFrame, top_k: int = 5):
    """
    input_df MUST be SCALED and a DataFrame
    """
    shap_values = _explainer(input_df)

    contributions = shap_values.values[0]
    feature_names = input_df.columns

    explanation = []
    for name, value in zip(feature_names, contributions):
        explanation.append({
            "feature": name,
            "impact": round(float(value), 4),
            "direction": "increases_risk" if value > 0 else "decreases_risk"
        })

    explanation = sorted(
        explanation,
        key=lambda x: abs(x["impact"]),
        reverse=True
    )

    return explanation[:top_k]
