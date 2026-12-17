from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from src.utils import ROOT, load_data, MODEL_PATH, METRICS_PATH, FEATURES

st.set_page_config(page_title="Healthcare Analytics", page_icon="🏥", layout="wide")
st.title("🏥 Healthcare Data Analytics & Educational Risk Prediction")
st.caption("Portfolio demonstration using synthetic data only. Not for diagnosis or medical decisions.")

@st.cache_data
def get_data():
    return load_data()

df = get_data()

st.sidebar.header("Dashboard filters")
age_groups = st.sidebar.multiselect(
    "Age group", sorted(df["age_group"].unique()),
    default=sorted(df["age_group"].unique())
)
genders = st.sidebar.multiselect(
    "Gender", sorted(df["gender"].unique()),
    default=sorted(df["gender"].unique())
)
bmi_categories = st.sidebar.multiselect(
    "BMI category", sorted(df["bmi_category"].unique()),
    default=sorted(df["bmi_category"].unique())
)

filtered = df[
    df["age_group"].isin(age_groups)
    & df["gender"].isin(genders)
    & df["bmi_category"].isin(bmi_categories)
]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Synthetic records", f"{len(filtered):,}")
c2.metric("Average age", f"{filtered['age'].mean():.1f}" if len(filtered) else "—")
c3.metric("Average BMI", f"{filtered['bmi'].mean():.1f}" if len(filtered) else "—")
c4.metric("Average glucose", f"{filtered['glucose'].mean():.1f}" if len(filtered) else "—")

st.info("All records and labels are synthetically generated for learning. The outcome column is not a real diagnosis.")
left, right = st.columns(2)
with left:
    st.subheader("Records by age group")
    if len(filtered):
        counts = filtered["age_group"].value_counts().sort_index()
        st.bar_chart(counts)
    else:
        st.warning("No records match the selected filters.")
with right:
    st.subheader("Educational demo outcome")
    if len(filtered):
        outcome_counts = filtered["educational_demo_outcome"].map(
            {0: "Demo class 0", 1: "Demo class 1"}
        ).value_counts()
        st.bar_chart(outcome_counts)

left, right = st.columns(2)
with left:
    st.subheader("Average glucose by BMI category")
    if len(filtered):
        st.bar_chart(filtered.groupby("bmi_category")["glucose"].mean())
with right:
    st.subheader("Systolic blood pressure category")
    if len(filtered):
        st.bar_chart(filtered["bp_category"].value_counts())

st.subheader("Filtered synthetic data")
st.dataframe(filtered.head(100), use_container_width=True)
st.caption("Showing up to 100 rows in the preview.")

st.divider()
st.header("Model evaluation")
if METRICS_PATH.exists():
    with open(METRICS_PATH, encoding="utf-8") as f:
        metrics = json.load(f)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{metrics['accuracy']:.1%}")
    m2.metric("Precision", f"{metrics['precision']:.1%}")
    m3.metric("Recall", f"{metrics['recall']:.1%}")
    m4.metric("F1-score", f"{metrics['f1_score']:.1%}")
    st.write("Confusion matrix (rows = actual class; columns = predicted class):")
    st.dataframe(pd.DataFrame(
        metrics["confusion_matrix"],
        index=["Actual 0", "Actual 1"],
        columns=["Predicted 0", "Predicted 1"]
    ))
else:
    st.warning("Model metrics not found. Run `python train_model.py` to train the model.")

st.divider()
st.header("Educational prediction demo")
st.warning("This demo is not a medical test and must not be used to assess a real person's health. Try only fictional/example values.")
if MODEL_PATH.exists():
    model = joblib.load(MODEL_PATH)
    with st.form("prediction_form"):
        a, b, c = st.columns(3)
        age = a.slider("Example age", 18, 85, 40)
        bmi = b.slider("Example BMI", 16.0, 48.0, 26.0, 0.5)
        glucose = c.slider("Example glucose value", 65, 240, 105)
        d, e, f = st.columns(3)
        systolic = d.slider("Example systolic BP", 85, 210, 120)
        diastolic = e.slider("Example diastolic BP", 50, 130, 80)
        gender = f.selectbox("Example gender", ["Female", "Male"])
        g, h, i = st.columns(3)
        activity = g.selectbox("Example activity", ["Low", "Moderate", "High"])
        smoking = h.selectbox("Example smoking status", ["No", "Yes"])
        family = i.selectbox("Example family history", ["No", "Yes"])
        submitted = st.form_submit_button("Run educational demo")
    if submitted:
        sample = pd.DataFrame([{
            "age": age, "bmi": bmi, "glucose": glucose,
            "systolic_bp": systolic, "diastolic_bp": diastolic,
            "gender": gender, "physical_activity": activity,
            "smoking_status": smoking, "family_history": family
        }])[FEATURES]
        probability = float(model.predict_proba(sample)[0, 1])
        st.write(f"Model score for this fictional example: **{probability:.1%}**")
        st.caption("This is a model score from synthetic training data, not a real-world probability or clinical risk estimate.")
else:
    st.warning("Train the model first using `python train_model.py`.")

with st.expander("About this project"):
    st.write(
        "This project demonstrates a standard data analytics workflow: data generation, "
        "exploration, preprocessing, model training, evaluation, and dashboard reporting. "
        "Because the data is synthetic and the target label is artificially generated, "
        "the model is suitable only for software and analytics learning."
    )
