"""
Diabetes Risk Dashboard -- Streamlit Frontend
-----------------------------------------------
Calls the FastAPI backend's /predict and /explain endpoints and renders
a healthcare-style dashboard: risk banner, metric cards, SHAP feature
breakdown, waterfall plot, recommendations, and a downloadable PDF report.

Design intent: two-step flow.
  1) /predict  -> fast, shown immediately after clicking "Predict".
  2) /explain  -> heavier (SHAP waterfall plot), only called when the
                  user explicitly asks for the detailed report.
"""

import base64
import io
from datetime import datetime


import os
import requests
import streamlit as st
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image as RLImage,
)
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

API_URL = st.secrets.get("API_URL", "http://127.0.0.1:8000")

# ------------------------------------------------------------------
# Page setup
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Diabetes Risk Dashboard",
    page_icon="🩺",
    layout="wide",
)

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
CSS_PATH = os.path.join(CURRENT_DIR, "style.css")

with open(CSS_PATH) as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Session state -- needed to persist results across Streamlit reruns
# (e.g. clicking "Generate Explanation" shouldn't lose the prediction)
if "predict_result" not in st.session_state:
    st.session_state.predict_result = None
if "explain_result" not in st.session_state:
    st.session_state.explain_result = None
if "last_input" not in st.session_state:
    st.session_state.last_input = None


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
def risk_badge(probability: float):
    """Return (label, css_class) for the risk banner."""
    if probability < 0.30:
        return "🟢 Low Risk", "risk-low"
    if probability < 0.70:
        return "🟡 Moderate Risk", "risk-moderate"
    return "🔴 High Risk", "risk-high"


def render_header():
    st.markdown(
        """
        <div class="app-header">
            <div class="app-header-title">🩺 Diabetes Risk Dashboard</div>
            <div class="app-header-subtitle">
                AI-assisted diabetes risk screening with explainable predictions
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_inputs() -> dict:
    st.sidebar.markdown("### 📝 Patient Details")
    inputs = {
        "Pregnancies": st.sidebar.number_input("Pregnancies", min_value=0.0, value=0.0, step=1.0),
        "Glucose": st.sidebar.number_input("Glucose (mg/dL)", min_value=0.0, value=100.0),
        "BloodPressure": st.sidebar.number_input("Blood Pressure (mm Hg)", min_value=0.0, value=70.0),
        "SkinThickness": st.sidebar.number_input("Skin Thickness (mm)", min_value=0.0, value=20.0),
        "Insulin": st.sidebar.number_input("Insulin (mu U/ml)", min_value=0.0, value=80.0),
        "BMI": st.sidebar.number_input("BMI", min_value=0.0, value=25.0),
        "DiabetesPedigreeFunction": st.sidebar.number_input(
            "Diabetes Pedigree Function", min_value=0.0, value=0.5, step=0.01
        ),
        "Age": st.sidebar.number_input("Age", min_value=0.0, value=30.0),
    }
    return inputs


def render_metric_cards(result: dict):
    label, css_class = risk_badge(result["probability"])
    st.markdown(f'<div class="risk-banner {css_class}">{label}</div>', unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Prediction</div>'
            f'<div class="metric-value">{result["prediction"]}</div></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Probability</div>'
            f'<div class="metric-value">{result["probability"]:.1%}</div></div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Model</div>'
            f'<div class="metric-value">{result["model"]}</div></div>',
            unsafe_allow_html=True,
        )

    st.progress(min(result["probability"], 1.0))


def render_top_features(top_features: list):
    st.markdown("#### 🔍 Why did the model predict this?")
    for item in top_features:
        arrow = "⬆" if item["impact"] > 0 else "⬇"
        badge_class = "feature-up" if item["impact"] > 0 else "feature-down"
        st.markdown(
            f'<div class="feature-row {badge_class}">'
            f'{arrow} <b>{item["feature"]}</b> '
            f'<span class="feature-impact">{item["impact"]:+.4f}</span> '
            f'<span class="feature-direction">{item["direction"]}</span>'
            f"</div>",
            unsafe_allow_html=True,
        )


def render_recommendations(recommendations: list):
    st.markdown("#### 💡 Recommendations")
    for rec in recommendations:
        st.markdown(f'<div class="recommendation-item">• {rec}</div>', unsafe_allow_html=True)


def render_disclaimer():
    st.markdown(
        """
        <div class="disclaimer-box">
        ⚠ <b>Medical Disclaimer</b><br>
        This tool uses a Machine Learning model trained on the Pima Indians
        Diabetes Dataset. Predictions are for <b>educational and
        decision-support purposes only</b> and must not be treated as a
        medical diagnosis or a substitute for professional medical advice.
        </div>
        """,
        unsafe_allow_html=True,
    )


def build_pdf_report(inputs: dict, result: dict, explain_result: dict | None = None) -> bytes:
    """Assemble a downloadable PDF summary of the prediction, entirely in memory."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, topMargin=2 * cm, bottomMargin=2 * cm)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("TitleStyle", parent=styles["Title"], textColor=colors.HexColor("#2563EB"))
    section_style = ParagraphStyle("SectionStyle", parent=styles["Heading2"], spaceBefore=14)

    elements = [
        Paragraph("Diabetes Risk Prediction Report", title_style),
        Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", styles["Normal"]),
        Spacer(1, 0.5 * cm),
        Paragraph("Patient Inputs", section_style),
        Table(
            [["Field", "Value"]] + [[k, str(v)] for k, v in inputs.items()],
            colWidths=[7 * cm, 7 * cm],
            style=TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2563EB")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                    ("FONTSIZE", (0, 0), (-1, -1), 9),
                ]
            ),
        ),
        Spacer(1, 0.5 * cm),
        Paragraph("Prediction Summary", section_style),
        Paragraph(f"<b>Prediction:</b> {result['prediction']}", styles["Normal"]),
        Paragraph(f"<b>Probability:</b> {result['probability']:.2%}", styles["Normal"]),
        Paragraph(f"<b>Model:</b> {result['model']}", styles["Normal"]),
        Spacer(1, 0.3 * cm),
        Paragraph("Top Contributing Features", section_style),
    ]

    for item in result["top_features"]:
        elements.append(
            Paragraph(f"• {item['feature']}: {item['impact']:+.4f} ({item['direction']})", styles["Normal"])
        )

    if explain_result:
        elements.append(Spacer(1, 0.3 * cm))
        elements.append(Paragraph("SHAP Waterfall Plot", section_style))
        img_bytes = base64.b64decode(explain_result["waterfall_plot_base64"])
        elements.append(RLImage(io.BytesIO(img_bytes), width=15 * cm, height=10 * cm))

        elements.append(Spacer(1, 0.3 * cm))
        elements.append(Paragraph("Recommendations", section_style))
        for rec in explain_result["recommendations"]:
            elements.append(Paragraph(f"• {rec}", styles["Normal"]))

    elements.append(Spacer(1, 0.5 * cm))
    elements.append(
        Paragraph(
            "Disclaimer: This report is generated by a Machine Learning model "
            "for educational purposes only and does not constitute a medical "
            "diagnosis.",
            styles["Italic"],
        )
    )

    doc.build(elements)
    buffer.seek(0)
    return buffer.read()


# ------------------------------------------------------------------
# Main app flow
# ------------------------------------------------------------------
render_header()
inputs = render_sidebar_inputs()
predict_clicked = st.sidebar.button("🔍 Predict Diabetes Risk", use_container_width=True)

if predict_clicked:
    st.session_state.last_input = inputs
    st.session_state.explain_result = None
    try:
        with st.spinner("Contacting backend... (may take up to a minute if it's waking up from sleep)"):
            response = requests.post(f"{API_URL}/predict", json=inputs, timeout=60)
        response.raise_for_status()
        st.session_state.predict_result = response.json()
    except requests.exceptions.ConnectionError:
        st.error("❌ Unable to connect to the FastAPI backend. Is it running on port 8000?")
        st.session_state.predict_result = None
    except requests.exceptions.Timeout:
        st.error("⏱ The backend took too long to respond. It may still be waking up — please try again in a few seconds.")
        st.session_state.predict_result = None
    except requests.exceptions.RequestException as e:
        st.error(f"❌ API Error: {e}")
        st.session_state.predict_result = None
        
if st.session_state.predict_result:
    result = st.session_state.predict_result
    render_metric_cards(result)
    st.divider()
    render_top_features(result["top_features"])
    st.divider()

    explain_clicked = st.button("📊 Generate Detailed Explanation & Report", use_container_width=True)

    if explain_clicked:
        try:
            response = requests.post(f"{API_URL}/explain", json=st.session_state.last_input, timeout=90)
            response.raise_for_status()
            st.session_state.explain_result = response.json()
        except requests.exceptions.ConnectionError:
            st.error("❌ Unable to connect to the FastAPI backend.")
        except requests.exceptions.RequestException as e:
            st.error(f"❌ API Error: {e}")

    if st.session_state.explain_result:
        explain_result = st.session_state.explain_result

        st.divider()
        st.markdown("#### 🌊 SHAP Waterfall Plot")
        img_bytes = base64.b64decode(explain_result["waterfall_plot_base64"])
        st.image(img_bytes, use_column_width=True)

        st.divider()
        render_recommendations(explain_result["recommendations"])

        st.divider()
        render_disclaimer()

        pdf_bytes = build_pdf_report(st.session_state.last_input, result, explain_result)
        st.download_button(
            "⬇ Download PDF Report",
            data=pdf_bytes,
            file_name="diabetes_risk_report.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
    else:
        render_disclaimer()
else:
    st.info("👈 Enter patient details in the sidebar and click **Predict Diabetes Risk** to begin.")