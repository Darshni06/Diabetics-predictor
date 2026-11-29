# Diabetes Risk Prediction System

An end-to-end ML web app that predicts diabetes risk and explains each prediction in plain language with SHAP.

**Live:** https://diabetes-predictor-practice.streamlit.app/ · **Case study:** https://darshni-portfolio.pages.dev/

## The problem
Most ML tutorials stop at a trained model with an accuracy figure. This project makes the model usable by a non-technical person: enter health metrics, get a risk prediction and see why.

## What it does
- Random Forest classifier on the Pima Indians Diabetes Dataset
- Per-prediction SHAP waterfall plot and feature contributions
- Dark healthcare-style dashboard with risk banners and metric cards
- Downloadable PDF report, generated in memory

## Results
| Metric | Score |
|---|---|
| F1 | 0.686 |
| ROC-AUC | 0.858 |

Six models were compared (Logistic Regression, KNN, SVM, Decision Tree, Random Forest, XGBoost) with GridSearchCV. Random Forest was chosen for balanced precision and recall on an imbalanced target, not raw accuracy.

## Key decisions
- **Split first, then clean.** Imputation medians come from the training set only, which avoids data leakage. The original pipeline leaked, and I fixed it.
- **Two-tier API:** a light `/predict` and a heavier `/explain` that builds the SHAP plot only on request.
- **Pinned Python versions** via `runtime.txt` after build failures on Render and Streamlit Cloud.

## Tech
Python, scikit-learn, XGBoost, SHAP, FastAPI, Streamlit, ReportLab, joblib, Render

## Run locally
```bash
git clone https://github.com/Darshni06/Diabetics-predictor
cd Diabetics-predictor
pip install -r requirements.txt
# backend
uvicorn ADD-FILE-NAME:app --reload
# frontend (new terminal)
streamlit run ADD-FILE-NAME
```

## Limitations
Trained on one public dataset. This is a demo, not a clinical tool. The free-tier backend can be slow on its first request.
