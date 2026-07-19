"""
Diabetes Prediction API
------------------------
FastAPI backend serving predictions and SHAP-based explanations from a
pre-trained Random Forest diabetes risk model.

Important: this service does NOT retrain or modify the underlying model,
scaler, or preprocessing logic (median imputation, feature order, scaling
rules). All of that is loaded exactly as produced by the training notebook
and reused as-is -- this file only adds serving, explainability, and
recommendation logic on top of it.
"""

import base64
import io
from typing import List, Optional

import joblib
import matplotlib
matplotlib.use("Agg")  # headless backend -- no GUI, no temp files
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from recommendations import build_recommendations

# ------------------------------------------------------------------
# Artifact paths (all produced by the training notebook -- unchanged)
# ------------------------------------------------------------------
MODEL_PATH = "diabetes_best_model.pkl"
SCALER_PATH = "scaler.pkl"
FEATURE_COLUMNS_PATH = "feature_columns.pkl"
TRAIN_MEDIANS_PATH = "train_medians.pkl"
MODEL_NAME_PATH = "model_name.pkl"
EXPLAINER_PATH = "shap_explainer.pkl"

# Models that were trained on scaled features (must match the training notebook)
SCALED_MODELS = {"Logistic Regression", "SVM", "KNN"}

try:
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    feature_columns = joblib.load(FEATURE_COLUMNS_PATH)
    train_medians = joblib.load(TRAIN_MEDIANS_PATH)
    model_name = joblib.load(MODEL_NAME_PATH)
    explainer = joblib.load(EXPLAINER_PATH)
except FileNotFoundError as exc:
    raise RuntimeError(
        f"Missing model artifact: {exc}. Make sure all .pkl files produced "
        "by the training notebook are present in the backend directory."
    ) from exc


# ------------------------------------------------------------------
# App setup
# ------------------------------------------------------------------
app = FastAPI(
    title="Diabetes Prediction API",
    description=(
        "Serves diabetes risk predictions and SHAP-based explanations from "
        "a pre-trained Random Forest model.\n\n"
        "**Educational use only -- not a substitute for professional "
        "medical advice.**"
    ),
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://diabetes-predictor-practice.streamlit.app/"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ------------------------------------------------------------------
# Request / response schemas
# ------------------------------------------------------------------
class DiabetesInput(BaseModel):
    Pregnancies: Optional[float] = Field(None, ge=0, description="Number of pregnancies")
    Glucose: Optional[float] = Field(None, ge=0, description="Plasma glucose concentration")
    BloodPressure: Optional[float] = Field(None, ge=0, description="Diastolic blood pressure (mm Hg)")
    SkinThickness: Optional[float] = Field(None, ge=0, description="Triceps skinfold thickness (mm)")
    Insulin: Optional[float] = Field(None, ge=0, description="2-Hour serum insulin (mu U/ml)")
    BMI: Optional[float] = Field(None, ge=0, description="Body mass index")
    DiabetesPedigreeFunction: Optional[float] = Field(None, ge=0, description="Diabetes pedigree function score")
    Age: Optional[float] = Field(None, ge=0, description="Age in years")

    class Config:
        json_schema_extra = {
            "example": {
                "Pregnancies": 2,
                "Glucose": 130,
                "BloodPressure": 70,
                "SkinThickness": 25,
                "Insulin": 80,
                "BMI": 28.5,
                "DiabetesPedigreeFunction": 0.45,
                "Age": 35,
            }
        }


class TopFeature(BaseModel):
    feature: str
    impact: float
    direction: str


class PredictionResponse(BaseModel):
    prediction: str
    probability: float
    model: str
    top_features: List[TopFeature]


class ExplainResponse(BaseModel):
    prediction: str
    probability: float
    model: str
    top_features: List[TopFeature]
    waterfall_plot_base64: str
    global_importance: dict
    recommendations: List[str]


# ------------------------------------------------------------------
# Shared preprocessing / inference helpers
# (kept identical in behaviour to the original notebook logic)
# ------------------------------------------------------------------
def preprocess(data: DiabetesInput) -> pd.DataFrame:
    """Convert validated input into a model-ready DataFrame.

    Applies the exact same column ordering and median-imputation used
    during training. Does not alter the medians -- only reuses them.
    """
    input_dict = data.model_dump()
    input_df = pd.DataFrame([input_dict])
    input_df = input_df[feature_columns]
    input_df = input_df.fillna(train_medians)
    return input_df


def to_model_space(input_df: pd.DataFrame):
    """Scale input only if the deployed model requires scaled features.

    Non-scaled models (e.g. Random Forest, XGBoost) keep receiving a
    DataFrame, exactly as before -- only the scaled-model path changes
    to a numpy array via the scaler.
    """
    if model_name in SCALED_MODELS:
        return scaler.transform(input_df)
    return input_df


def row_as_array(processed) -> np.ndarray:
    """Return a single flat feature vector regardless of DataFrame/ndarray."""
    if isinstance(processed, pd.DataFrame):
        return processed.values[0]
    return processed[0]


def run_inference(input_df: pd.DataFrame):
    processed = to_model_space(input_df)
    prediction = int(model.predict(processed)[0])
    probability = float(model.predict_proba(processed)[0][1])
    return prediction, probability, processed


def get_top_features(processed, top_n: int = 5):
    """Return top-N SHAP-ranked features plus the raw per-feature SHAP values."""
    shap_values = explainer.shap_values(processed)
    # TreeExplainer on this model returns shape (n_samples, n_features, n_classes)
    patient_shap = shap_values[0, :, 1] if np.ndim(shap_values) == 3 else shap_values[0]

    impacts = dict(zip(feature_columns, patient_shap))
    sorted_impacts = sorted(impacts.items(), key=lambda x: abs(x[1]), reverse=True)

    top_features = [
        {
            "feature": feature,
            "impact": round(float(impact), 4),
            "direction": "Increase Risk" if impact > 0 else "Decrease Risk",
        }
        for feature, impact in sorted_impacts[:top_n]
    ]
    return top_features, patient_shap


def make_waterfall_plot(patient_shap: np.ndarray, processed_row: np.ndarray) -> str:
    """Render a SHAP waterfall plot fully in-memory and return it as base64 PNG.

    Nothing is written to disk -- the figure exists only for the duration
    of this request.
    """
    expected_value = explainer.expected_value
    base_value = expected_value[1] if isinstance(expected_value, (list, np.ndarray)) else expected_value

    explanation = shap.Explanation(
        values=patient_shap,
        base_values=base_value,
        data=processed_row,
        feature_names=feature_columns,
    )

    fig = plt.figure(figsize=(9, 6))
    shap.plots.waterfall(explanation, show=False)

    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", bbox_inches="tight", dpi=150)
    plt.close(fig)
    buffer.seek(0)

    return base64.b64encode(buffer.read()).decode("utf-8")


def get_global_importance() -> dict:
    """Model-level (not patient-specific) feature importance, sorted descending."""
    if not hasattr(model, "feature_importances_"):
        return {}
    importances = dict(zip(feature_columns, model.feature_importances_.tolist()))
    return dict(sorted(importances.items(), key=lambda x: x[1], reverse=True))


# ------------------------------------------------------------------
# Endpoints
# ------------------------------------------------------------------
@app.get("/", tags=["Health"], summary="Liveness check")
def health_check():
    """Confirms the API is running and reports which model is loaded."""
    return {"status": "ok", "model": model_name}


@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["Prediction"],
    summary="Lightweight diabetes risk prediction",
)
def predict(data: DiabetesInput):
    """Returns prediction, probability, and top-5 SHAP features.

    Intentionally lightweight -- no plots are generated here. Use
    `/explain` for the full explainability report.
    """
    try:
        input_df = preprocess(data)
        prediction, probability, processed = run_inference(input_df)
        top_features, _ = get_top_features(processed)

        return {
            "prediction": "Diabetic" if prediction == 1 else "Non-Diabetic",
            "probability": round(probability, 4),
            "model": model_name,
            "top_features": top_features,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc


@app.post(
    "/explain",
    response_model=ExplainResponse,
    tags=["Explainability"],
    summary="Full SHAP explainability report",
)
def explain(data: DiabetesInput):
    """Returns everything `/predict` returns, plus a SHAP waterfall plot
    (base64 PNG, generated in-memory), global feature importance, and
    SHAP-driven educational recommendations.

    Heavier than `/predict` -- call it only when the user opens the
    detailed explanation view.
    """
    try:
        input_df = preprocess(data)
        prediction, probability, processed = run_inference(input_df)
        top_features, patient_shap = get_top_features(processed)

        processed_row = row_as_array(processed)
        waterfall_b64 = make_waterfall_plot(patient_shap, processed_row)
        global_importance = get_global_importance()
        recommendations = build_recommendations(top_features)

        return {
            "prediction": "Diabetic" if prediction == 1 else "Non-Diabetic",
            "probability": round(probability, 4),
            "model": model_name,
            "top_features": top_features,
            "waterfall_plot_base64": waterfall_b64,
            "global_importance": global_importance,
            "recommendations": recommendations,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Explanation failed: {exc}") from exc