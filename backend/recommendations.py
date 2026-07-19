"""
Recommendation Engine
----------------------
Turns SHAP feature contributions into short, educational lifestyle
recommendations. This is NOT a diagnostic tool -- it only highlights the
factors that most influenced a specific prediction and suggests general,
non-clinical next steps.
"""

from typing import Dict, List

FEATURE_RECOMMENDATIONS: Dict[str, str] = {
    "Glucose": (
        "Glucose is a major contributor to this result -- consider regular "
        "blood sugar monitoring and reducing refined sugar intake."
    ),
    "BMI": (
        "BMI is heavily influencing this result -- a gradual weight "
        "management plan combining diet and physical activity can help."
    ),
    "Age": (
        "Age is a non-modifiable risk factor -- focus on the factors you "
        "can control, such as diet, weight, and activity level."
    ),
    "BloodPressure": (
        "Blood pressure is contributing to this result -- consider reducing "
        "sodium intake and monitoring it regularly."
    ),
    "Insulin": (
        "Insulin levels are a key factor here -- discuss insulin resistance "
        "screening with a healthcare provider."
    ),
    "SkinThickness": (
        "Skinfold thickness is contributing to this prediction -- this "
        "often correlates with body fat distribution."
    ),
    "DiabetesPedigreeFunction": (
        "Family history is playing a role here -- routine screening is "
        "especially valuable given genetic predisposition."
    ),
    "Pregnancies": (
        "Pregnancy history is a contributing factor -- regular postpartum "
        "glucose screening is advisable."
    ),
}

GENERIC_LOW_RISK_MESSAGE = (
    "No single factor stood out as a major risk driver for this prediction. "
    "Keep up routine checkups and a balanced lifestyle to maintain this."
)

DISCLAIMER_MESSAGE = (
    "This is an educational tool, not a medical diagnosis. Please consult a "
    "doctor for clinical evaluation."
)


def build_recommendations(top_features: List[dict], max_items: int = 3) -> List[str]:
    """Return educational, SHAP-driven recommendations.

    Only features that *increase* risk are turned into action items --
    protective (risk-decreasing) features don't need one. If nothing is
    pushing risk up, a generic maintenance message is returned instead.
    """
    risk_increasing = [f for f in top_features if f["direction"] == "Increase Risk"]

    if not risk_increasing:
        return [GENERIC_LOW_RISK_MESSAGE, DISCLAIMER_MESSAGE]

    recommendations = []
    for item in risk_increasing[:max_items]:
        message = FEATURE_RECOMMENDATIONS.get(
            item["feature"],
            f"{item['feature']} is contributing to this result -- discuss it "
            "with a healthcare professional.",
        )
        recommendations.append(message)

    recommendations.append(DISCLAIMER_MESSAGE)
    return recommendations