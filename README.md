# 🩺 Diabetes Risk Prediction System

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end Machine Learning application that predicts diabetes risk from
patient health metrics, explains **why** the model made that prediction using
SHAP, and presents everything through a healthcare-style dashboard with a
downloadable PDF report.

🔗 **Live App:** [diabetes-predictor-practice.streamlit.app/](https://diabetes-predictor-practice.streamlit.app/)
🔗 **API Docs:** [diabetics-predictor-gsf4.onrender.com/docs](https://diabetics-predictor-gsf4.onrender.com/docs)

---

## 📋 Table of Contents

- [Overview](#-project-overview)
- [Problem Statement](#-problem-statement)
- [Dataset](#-dataset)
- [ML Workflow](#-ml-workflow)
- [Model Comparison](#-model-comparison)
- [Evaluation Metrics](#-evaluation-metrics-final-model--random-forest)
- [SHAP Explainability](#-shap-explainability)
- [Architecture](#️-architecture)
- [Tech Stack](#️-tech-stack)
- [Project Structure](#-project-structure)
- [Installation](#️-installation)
- [Usage](#️-usage)
- [Screenshots](#-screenshots)
- [Deployment](#-deployment)
- [Future Scope](#-future-scope)
- [Disclaimer](#️-disclaimer)

---

## 📋 Project Overview

Diabetes is a growing global health concern, and early risk screening can
help people seek medical attention sooner. This project trains and compares
several classification models on the Pima Indians Diabetes Dataset, selects
the best-performing model, and serves it through a FastAPI backend and a
Streamlit frontend — with SHAP explainability built into every prediction so
the result is never a black box.

## ❓ Problem Statement

Given a patient's health metrics (glucose level, BMI, blood pressure, age,
etc.), predict the likelihood that they have diabetes, and clearly
communicate **which factors drove that specific prediction** — not just a
single probability number.

## 📊 Dataset

**Pima Indians Diabetes Dataset**
- 768 patient records, 8 features + 1 binary target (`Outcome`)
- Features: `Pregnancies`, `Glucose`, `BloodPressure`, `SkinThickness`,
  `Insulin`, `BMI`, `DiabetesPedigreeFunction`, `Age`
- Several features use `0` as a placeholder for missing data (e.g. Glucose,
  BloodPressure, BMI), handled explicitly during cleaning.

## 🔄 ML Workflow

1. **Data Quality Check** — inspect distributions, missing/zero values, class balance.
2. **Train/Test Split first** — done *before* any imputation to avoid data leakage.
3. **Data Cleaning** — zero-value placeholders replaced with the **training-set median only** (medians saved for reuse at inference time — test data and future data always reuse the train-derived median, never their own).
4. **Feature Scaling** — `StandardScaler`, fit on training data only.
5. **Model Comparison** — Logistic Regression, KNN, SVM, Decision Tree, Random Forest, XGBoost.
6. **Hyperparameter Tuning** — `GridSearchCV` per model.
7. **Evaluation** — Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix.
8. **Explainability** — SHAP `TreeExplainer` for per-prediction and global feature importance.
9. **Serialization** — model, scaler, medians, feature order, and SHAP explainer all saved with `joblib` for deployment.

## 🏆 Model Comparison

| Model | Accuracy | CV Mean | Precision | Recall | F1 Score |
|---|---|---|---|---|---|
| **Random Forest** | **0.7922** | 0.7491 | 0.7292 | 0.6481 | **0.6863** |
| SVM | 0.7662 | 0.7410 | 0.6875 | 0.6111 | 0.6471 |
| XGBoost | 0.7597 | 0.7231 | 0.6667 | 0.6296 | 0.6476 |
| KNN | 0.7597 | 0.7361 | 0.6735 | 0.6111 | 0.6408 |
| Logistic Regression | 0.7403 | 0.7654 | 0.6458 | 0.5741 | 0.6078 |
| Decision Tree | 0.6948 | 0.6823 | 0.5660 | 0.5556 | 0.5607 |

**Random Forest** was selected as the deployed model based on the highest F1 score.

## 📈 Evaluation Metrics (Final Model — Random Forest)

```
              precision    recall  f1-score   support

           0       0.80      0.86      0.83       100
           1       0.70      0.59      0.64        54

    accuracy                           0.77       154
```

**ROC-AUC Score: 0.8578**

## 🧠 SHAP Explainability

Every prediction includes:
- **Top contributing features** — per-patient, ranked by absolute SHAP impact
- **SHAP waterfall plot** — visualizes exactly how each feature pushed the prediction up or down from the baseline
- **Global feature importance** — model-level ranking, independent of any single patient
- **SHAP-driven recommendations** — plain-language, educational suggestions based on which features increased risk

## 🏗️ Architecture

```
┌──────────────────┐        HTTPS/JSON        ┌──────────────────┐
│   Streamlit UI     │  ──────────────────────▶  │   FastAPI Backend  │
│  (Streamlit Cloud)  │  ◀──────────────────────  │      (Render)        │
└──────────────────┘                            └──────────────────┘
                                                        │
                                                        ▼
                                          model / scaler / medians /
                                          SHAP explainer (.pkl artifacts)
```

- **`/predict`** — lightweight endpoint: prediction, probability, top-5 SHAP features.
- **`/explain`** — heavier endpoint: adds a SHAP waterfall plot (generated in-memory, never written to disk), global feature importance, and recommendations. Called only when the user opens the detailed explanation view.

## 🛠️ Tech Stack

- **Backend:** FastAPI, Pydantic, Uvicorn
- **ML:** scikit-learn, XGBoost, SHAP, joblib, pandas, NumPy
- **Frontend:** Streamlit, custom CSS (dark healthcare theme)
- **Reporting:** ReportLab (in-memory PDF generation)
- **Hosting:** Render (backend), Streamlit Community Cloud (frontend)

## 📁 Project Structure

```
Diabetes-Risk-Prediction/
├── backend/
│   ├── app.py                     # FastAPI app (predict + explain endpoints)
│   ├── recommendations.py         # SHAP-driven recommendation engine
│   ├── requirements.txt           # Backend-only dependencies
│   ├── runtime.txt                # Pinned Python version (Render)
│   ├── diabetes_best_model.pkl
│   ├── scaler.pkl
│   ├── feature_columns.pkl
│   ├── train_medians.pkl
│   ├── model_name.pkl
│   └── shap_explainer.pkl
├── frontend/
│   ├── streamlit_app.py           # Healthcare dashboard UI
│   ├── style.css                  # Custom dashboard styling
│   ├── requirements.txt           # Frontend-only dependencies
│   └── .python-version            # Pinned Python version (Streamlit Cloud)
├── notebook/
│   └── v2_model_to_predict_diabetes_final.ipynb
├── screenshots/
├── requirements.txt
├── .gitignore
└── README.md
```

## ⚙️ Installation

```bash
git clone https://github.com/<your-username>/diabetes-risk-prediction.git
cd diabetes-risk-prediction
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## ▶️ Usage

**1. Start the backend (from `backend/`):**
```bash
cd backend
uvicorn app:app --reload
```
API docs available at `http://127.0.0.1:8000/docs`.

**2. Start the frontend (from `frontend/`, in a separate terminal):**
```bash
cd frontend
streamlit run streamlit_app.py
```
Dashboard available at `http://localhost:8501`.

## 📸 Screenshots

_Add screenshots of the dashboard, prediction result, and waterfall plot to `screenshots/` and reference them here._

## 🚀 Deployment

- **Backend:** deployed on [Render](https://render.com) as a FastAPI web service (`uvicorn app:app --host 0.0.0.0 --port $PORT`), with Python pinned via `runtime.txt` to avoid wheel-build failures on newer Python images.
- **Frontend:** deployed on [Streamlit Community Cloud](https://share.streamlit.io), pointing `API_URL` (via `st.secrets`) to the deployed backend URL. Uses its own lightweight `frontend/requirements.txt` so it never installs backend-only ML packages.
- All `.pkl` artifacts ship alongside `backend/app.py` — they are the trained pipeline, not regenerated at runtime.

## 🔮 Future Scope

- Generalize the training notebook into a parameterized pipeline reusable across other structured medical datasets.
- Combine the scaler and model into a single `sklearn.Pipeline` object for cleaner serialization.
- Add authentication and patient history storage for longitudinal tracking.
- Expand explainability with SHAP force plots and dependence plots.
- Add automated model retraining/monitoring for drift detection.

## ⚠️ Disclaimer

This project is for **educational and portfolio purposes only**. It is not a
certified medical device and must not be used for real clinical diagnosis or
treatment decisions. Always consult a qualified healthcare professional.

## 🙏 Acknowledgements

- Pima Indians Diabetes Dataset (UCI Machine Learning Repository / Kaggle)
- SHAP (SHapley Additive exPlanations) library
- scikit-learn, XGBoost, FastAPI, and Streamlit open-source communities

## 📄 License

MIT License — free to use, modify, and share with attribution.