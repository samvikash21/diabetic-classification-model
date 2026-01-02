# app.py
# Requirements:
# pip install streamlit pandas scikit-learn joblib
# (This version intentionally excludes SHAP and focuses on prediction + the FBS < 90 rule)

import streamlit as st
import pandas as pd
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="Diabetic Prediction Dashboard (FBS rule)", layout="centered")

# -----------------------
# Model utilities
# -----------------------
@st.cache_resource
def load_model(path: str = "random_forest_model.joblib"):
    try:
        model = joblib.load(path)
        return model
    except Exception:
        return None


def create_sample_model(path: str = "random_forest_model.joblib"):
    """Create and save a demo RandomForest model trained on synthetic data."""
    rng = np.random.RandomState(42)
    n = 1000
    FBS = rng.normal(loc=110, scale=25, size=n).clip(60, 300)
    Age = rng.normal(loc=50, scale=12, size=n).clip(18, 90)
    height = rng.normal(loc=165, scale=10, size=n).clip(140, 200)
    wc_hc = rng.normal(loc=0.9, scale=0.12, size=n).clip(0.6, 1.5)

    df = pd.DataFrame({
        "FBS": FBS,
        "Age": Age,
        "height": height,
        "WC/HC": wc_hc
    })

    # Simple rule-based labels for demo
    labels = []
    for f in df["FBS"]:
        if f >= 126:
            labels.append("Diabetic")
        elif 100 <= f < 126:
            labels.append("Prediabetic")
        else:
            labels.append("Normal")
    df["label"] = labels

    X = df[["FBS", "Age", "height", "WC/HC"]]
    y = df["label"]

    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X, y)
    joblib.dump(clf, path)
    return clf


# -----------------------
# App UI
# -----------------------
st.title("Diabetic & Prediabetic Prediction Dashboard — FBS rule applied")

st.markdown(
    "Rule: **If FBS < 90 mg/dL, the patient will be labeled `Non-diabetic` (rule override).**\n\n"
    "Otherwise the trained model's prediction is used."
)

# Sidebar inputs & model controls
st.sidebar.header("Input features")
fbs = st.sidebar.number_input("Fasting Blood Sugar (FBS, mg/dL)", value=100.0, min_value=0.0, max_value=1000.0, step=1.0)
age = st.sidebar.number_input("Age (years)", value=50.0, min_value=1.0, max_value=120.0, step=1.0)
height = st.sidebar.number_input("Height (cm)", value=160.0, min_value=50.0, max_value=250.0, step=1.0)
wc_hc = st.sidebar.number_input("WC/HC (Waist-to-Hip ratio)", value=0.9, min_value=0.1, max_value=2.0, format="%.2f")

st.sidebar.markdown("---")
st.sidebar.markdown("Model file: `random_forest_model.joblib` (place in app folder)")

if st.sidebar.button("Create sample model (demo)"):
    with st.spinner("Creating sample model..."):
        try:
            create_sample_model("random_forest_model.joblib")
            st.sidebar.success("Sample model created.")
        except Exception as e:
            st.sidebar.error(f"Failed to create sample model: {e}")

# Load model
rf_model_selected = load_model("random_forest_model.joblib")
if rf_model_selected is None:
    st.warning("Model file 'random_forest_model.joblib' not found. Use 'Create sample model (demo)' or place your own model in the app folder.")
    st.stop()

# Session state for history
if "predictions_history" not in st.session_state:
    st.session_state.predictions_history = []

# Predict button
if st.sidebar.button("Predict"):
    # Build input DataFrame
    input_data = pd.DataFrame({
        "FBS": [fbs],
        "Age": [age],
        "height": [height],
        "WC/HC": [wc_hc]
    })

    # Align features to model (best-effort)
    try:
        feature_order = list(rf_model_selected.feature_names_in_)
        input_data = input_data[feature_order]
    except Exception:
        predefined_order = ["FBS", "Age", "height", "WC/HC"]
        if all(col in input_data.columns for col in predefined_order):
            input_data = input_data[predefined_order]
        else:
            st.error("Could not verify model feature order. Required: FBS, Age, height, WC/HC.")
            st.stop()

    # Apply FBS < 90 rule override
    if fbs < 90:
        predicted_label = "Non-diabetic"
        rule_applied = True
    else:
        # Make prediction with model
        try:
            prediction = rf_model_selected.predict(input_data)
            predicted_label = prediction[0]
            rule_applied = False
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.stop()

    # Show prediction & whether rule applied
    st.subheader("Prediction")
    if rule_applied:
        st.success(f"Rule applied: FBS < 90 → Predicted status: **{predicted_label}**")
        st.caption("Note: This prediction was decided by the FBS < 90 rule and not the model.")
    else:
        st.success(f"Model prediction: **{predicted_label}**")

    # Save to history (include whether rule applied)
    st.session_state.predictions_history.append({
        "FBS": fbs,
        "Age": age,
        "height": height,
        "WC/HC": wc_hc,
        "Prediction": predicted_label,
        "RuleApplied": rule_applied
    })

    # Recommendations (include Non-diabetic guidance)
    st.subheader("Recommendations")
    if predicted_label == "Prediabetic":
        st.markdown(
            """
- **Diet:** Balanced diet — fruits, vegetables, whole grains, lean protein. Limit sugary drinks and processed foods.
- **Exercise:** Aim for ≥150 minutes of moderate aerobic exercise per week.
- **Weight management:** Losing 5–10% body weight helps reduce risk.
- **Monitoring:** Regular blood sugar monitoring as advised by a clinician.
"""
        )
    elif predicted_label == "Diabetic":
        st.markdown(
            """
- **Diet:** Follow a meal plan; monitor carbohydrate intake and timing.
- **Exercise:** Regular physical activity; consult your healthcare provider.
- **Medication:** Take prescribed medicines as directed.
- **Monitoring:** Frequent blood sugar checks; foot and eye care; regular follow-ups.
"""
        )
    elif predicted_label == "Non-diabetic" or predicted_label == "Normal":
        st.markdown(
            """
- **General:** FBS < 90 suggests low-normal fasting glucose; continue a healthy lifestyle.
- **Diet:** Maintain balanced meals; avoid excessive simple sugars.
- **Monitoring:** Routine check-ups as advised. If symptomatic (dizziness, fainting) seek clinical review.
"""
        )
    else:
        st.write("No tailored recommendations. Consult a healthcare professional for personalized advice.")

    st.info("Disclaimer: This dashboard provides a model-based prediction and a simple rule override; it is NOT a medical diagnosis. Consult a clinician for healthcare decisions.")

# -----------------------
# Prediction history section
# -----------------------
st.header("Prediction history (current session)")
if st.session_state.predictions_history:
    history_df = pd.DataFrame(st.session_state.predictions_history)
    st.dataframe(history_df)
    csv_bytes = history_df.to_csv(index=False).encode("utf-8")
    st.download_button("Download history as CSV", data=csv_bytes, file_name="predictions_history.csv", mime="text/csv")
else:
    st.write("No predictions yet this session. Use the sidebar to enter inputs and click Predict.")
