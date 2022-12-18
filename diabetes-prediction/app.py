import streamlit as st
import numpy as np
import joblib
import os
import json
import time

st.set_page_config(page_title="Diabetes Risk Predictor", page_icon="🩺", layout="centered")

# region agent log
DEBUG_LOG_PATH = "debug-5ccc22.log"


def _debug_log(run_id, hypothesis_id, location, message, data):
    payload = {
        "sessionId": "5ccc22",
        "runId": run_id,
        "hypothesisId": hypothesis_id,
        "location": location,
        "message": message,
        "data": data,
        "timestamp": int(time.time() * 1000),
    }
    try:
        with open(DEBUG_LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=True) + "\n")
    except Exception:
        pass
# endregion

# ── Load model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    model_path = "model/diabetes_rf_model.pkl"
    scaler_path = "model/scaler.pkl"
    if not os.path.exists(model_path):
        st.error("Model not found. Please run the notebook first to train and save the model.")
        st.stop()
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    # region agent log
    _debug_log(
        "pre-fix",
        "H2",
        "app.py:load_model",
        "Loaded model and scaler metadata",
        {
            "model_class": type(model).__name__,
            "model_n_features_in": int(getattr(model, "n_features_in_", -1)),
            "scaler_class": type(scaler).__name__,
            "scaler_n_features_in": int(getattr(scaler, "n_features_in_", -1)),
            "scaler_feature_names_in": list(getattr(scaler, "feature_names_in_", [])),
        },
    )
    # endregion
    return model, scaler

model, scaler = load_model()

# ── Styling ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.result-positive {
    background-color: #ffe4e4;
    border-left: 5px solid #e53935;
    padding: 16px 20px;
    border-radius: 8px;
    font-size: 18px;
    font-weight: 600;
    color: #b71c1c;
    margin-top: 16px;
}
.result-negative {
    background-color: #e8f5e9;
    border-left: 5px solid #43a047;
    padding: 16px 20px;
    border-radius: 8px;
    font-size: 18px;
    font-weight: 600;
    color: #1b5e20;
    margin-top: 16px;
}
.disclaimer {
    font-size: 12px;
    color: #888;
    margin-top: 24px;
    padding-top: 12px;
    border-top: 1px solid #eee;
}
</style>
""", unsafe_allow_html=True)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("# 🩺 Diabetes Risk Predictor")
st.markdown("Enter the patient's clinical measurements below to predict diabetes risk.")
st.markdown("---")

# ── Input form ────────────────────────────────────────────────────────────────
st.markdown("### Patient Information")

col1, col2 = st.columns(2)

with col1:
    pregnancies = st.number_input("Number of Pregnancies", min_value=0, max_value=20, value=1, step=1)
    glucose = st.number_input("Glucose Level (mg/dL)", min_value=0, max_value=300, value=117)
    blood_pressure = st.number_input("Blood Pressure (mm Hg)", min_value=0, max_value=200, value=72)
    skin_thickness = st.number_input("Skin Thickness (mm)", min_value=0, max_value=100, value=23)

with col2:
    insulin = st.number_input("Insulin Level (μU/mL)", min_value=0, max_value=900, value=30)
    bmi = st.number_input("BMI", min_value=0.0, max_value=70.0, value=32.0, step=0.1, format="%.1f")
    dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.372, step=0.001, format="%.3f")
    age = st.number_input("Age (years)", min_value=21, max_value=120, value=29, step=1)

st.markdown("---")

# ── Prediction ────────────────────────────────────────────────────────────────
if st.button("🔍 Predict Diabetes Risk", use_container_width=True):
    input_data = np.array([[pregnancies, glucose, blood_pressure, skin_thickness,
                            insulin, bmi, dpf, age]])
    # region agent log
    _debug_log(
        "pre-fix",
        "H1",
        "app.py:predict_button_input",
        "Constructed input_data for prediction",
        {
            "input_shape": list(input_data.shape),
            "input_feature_count": int(input_data.shape[1]),
            "input_values": [float(v) for v in input_data[0].tolist()],
        },
    )
    _debug_log(
        "pre-fix",
        "H4",
        "app.py:predict_button_expected",
        "Scaler expected feature configuration before transform",
        {
            "scaler_n_features_in": int(getattr(scaler, "n_features_in_", -1)),
            "scaler_feature_names_in": list(getattr(scaler, "feature_names_in_", [])),
        },
    )
    # endregion
    scaler_expected = int(getattr(scaler, "n_features_in_", -1))
    model_expected = int(getattr(model, "n_features_in_", -1))
    input_features = int(input_data.shape[1])

    if scaler_expected == input_features == model_expected:
        try:
            model_input = scaler.transform(input_data)
            # region agent log
            _debug_log(
                "post-fix",
                "H3",
                "app.py:scaler_transform_success",
                "Applied scaler transform because feature counts align",
                {
                    "input_features": input_features,
                    "scaler_expected": scaler_expected,
                    "model_expected": model_expected,
                },
            )
            # endregion
        except Exception as e:
            # region agent log
            _debug_log(
                "post-fix",
                "H3",
                "app.py:scaler_transform_exception",
                "Scaler transform failed despite aligned feature counts",
                {
                    "error_type": type(e).__name__,
                    "error_message": str(e),
                    "input_shape": list(input_data.shape),
                    "scaler_n_features_in": scaler_expected,
                },
            )
            # endregion
            raise
    elif model_expected == input_features:
        model_input = input_data
        # region agent log
        _debug_log(
            "post-fix",
            "H5",
            "app.py:skip_scaler_due_to_schema_mismatch",
            "Skipped scaler because scaler schema mismatched input/model schema",
            {
                "input_features": input_features,
                "scaler_expected": scaler_expected,
                "model_expected": model_expected,
            },
        )
        # endregion
    else:
        # region agent log
        _debug_log(
            "post-fix",
            "H5",
            "app.py:hard_schema_mismatch",
            "Input schema does not match model requirements",
            {
                "input_features": input_features,
                "scaler_expected": scaler_expected,
                "model_expected": model_expected,
            },
        )
        # endregion
        st.error(
            "Input schema mismatch: app collects "
            f"{input_features} features, model expects {model_expected}."
        )
        st.stop()

    prediction = model.predict(model_input)[0]
    probability = model.predict_proba(model_input)[0]
    confidence = probability[prediction] * 100

    st.markdown("### Result")

    if prediction == 1:
        st.markdown(f'<div class="result-positive">⚠️ High Risk of Diabetes &nbsp;|&nbsp; Confidence: {confidence:.1f}%</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="result-negative">✅ Low Risk of Diabetes &nbsp;|&nbsp; Confidence: {confidence:.1f}%</div>', unsafe_allow_html=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.metric("Probability: No Diabetes", f"{probability[0]*100:.1f}%")
    with col_b:
        st.metric("Probability: Diabetes", f"{probability[1]*100:.1f}%")

    with st.expander("Model Info"):
        st.write("**Algorithm:** Random Forest Classifier")
        st.write("**Test Accuracy:** 88.83%")
        st.write("**Dataset:** Pima Indian Diabetes Dataset (NIDDK)")
        st.write("**Features used:** Pregnancies, Glucose, Blood Pressure, Skin Thickness, Insulin, BMI, Diabetes Pedigree Function, Age")

st.markdown('<div class="disclaimer">⚠️ This tool is for educational and research purposes only. It is not a substitute for professional medical advice, diagnosis, or treatment.</div>', unsafe_allow_html=True)
