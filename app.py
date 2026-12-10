"""Telco Customer Churn - Streamlit demo app.

Run locally:  streamlit run app.py
"""
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

MODEL_PATH = Path(__file__).parent / "models" / "churn_model.joblib"

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="wide")


# ---------- Loading ----------
@st.cache_resource
def load_artifact():
    return joblib.load(MODEL_PATH)


@st.cache_resource
def load_explainer(_model):
    try:
        return shap.TreeExplainer(_model)
    except Exception:
        return None  # e.g. LogisticRegression: skip explanations


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Same cleaning as the training notebook."""
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    if pd.api.types.is_numeric_dtype(df["SeniorCitizen"]):  # raw data uses 0/1
        df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    return df


artifact = load_artifact()
pipeline = artifact["pipeline"]
THRESHOLD = artifact["threshold"]
FEATURES = artifact["num_cols"] + artifact["cat_cols"]
prep = pipeline.named_steps["prep"]
model = pipeline.named_steps["model"]
explainer = load_explainer(model)


def predict(df: pd.DataFrame) -> np.ndarray:
    return pipeline.predict_proba(clean(df)[FEATURES])[:, 1]


def explain_one(row: pd.DataFrame):
    if explainer is None:
        return None
    enc = pd.DataFrame(prep.transform(clean(row)[FEATURES]), columns=prep.get_feature_names_out())
    sv = explainer(enc)
    if sv.values.ndim == 3:  # RandomForest gives one set per class
        sv = sv[:, :, 1]
    return sv[0]


# ---------- Header ----------
st.title("📉 Customer Churn Predictor")
st.caption(
    f"Model: **{artifact['model_name']}** · Decision threshold: **{THRESHOLD:.2f}** · "
    "Trained on the IBM Telco Customer Churn dataset"
)

tab_single, tab_batch, tab_about = st.tabs(["Single customer", "Batch (CSV upload)", "About"])

# ---------- Single customer ----------
with tab_single:
    with st.form("customer"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.subheader("Account")
            tenure = st.slider("Tenure (months)", 0, 72, 6)
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            payment = st.selectbox("Payment method", [
                "Electronic check", "Mailed check",
                "Bank transfer (automatic)", "Credit card (automatic)"])
            paperless = st.radio("Paperless billing", ["Yes", "No"], horizontal=True)
            monthly = st.number_input("Monthly charges ($)", 15.0, 125.0, 75.0, step=0.5)
            total = st.number_input("Total charges ($)", 0.0, 10000.0, float(monthly * tenure), step=10.0)
        with c2:
            st.subheader("Services")
            phone = st.radio("Phone service", ["Yes", "No"], horizontal=True)
            multi = st.selectbox("Multiple lines",
                                 ["No", "Yes"] if phone == "Yes" else ["No phone service"])
            internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
            addon_opts = ["No", "Yes"] if internet != "No" else ["No internet service"]
            security = st.selectbox("Online security", addon_opts)
            backup = st.selectbox("Online backup", addon_opts)
            device = st.selectbox("Device protection", addon_opts)
            support = st.selectbox("Tech support", addon_opts)
            tv = st.selectbox("Streaming TV", addon_opts)
            movies = st.selectbox("Streaming movies", addon_opts)
        with c3:
            st.subheader("Customer")
            gender = st.radio("Gender", ["Female", "Male"], horizontal=True)
            senior = st.radio("Senior citizen", ["No", "Yes"], horizontal=True)
            partner = st.radio("Partner", ["No", "Yes"], horizontal=True)
            dependents = st.radio("Dependents", ["No", "Yes"], horizontal=True)
        submitted = st.form_submit_button("Predict churn risk", type="primary")

    if submitted:
        row = pd.DataFrame([{
            "gender": gender, "SeniorCitizen": senior, "Partner": partner, "Dependents": dependents,
            "tenure": tenure, "PhoneService": phone, "MultipleLines": multi,
            "InternetService": internet, "OnlineSecurity": security, "OnlineBackup": backup,
            "DeviceProtection": device, "TechSupport": support, "StreamingTV": tv,
            "StreamingMovies": movies, "Contract": contract, "PaperlessBilling": paperless,
            "PaymentMethod": payment, "MonthlyCharges": monthly, "TotalCharges": total,
        }])
        p = float(predict(row)[0])
        flagged = p >= THRESHOLD

        m1, m2 = st.columns([1, 2])
        with m1:
            st.metric("Churn risk score", f"{p:.0%}")
            st.progress(min(p, 1.0))
            if flagged:
                st.error("**High risk**: recommend a retention offer")
            else:
                st.success("**Low risk**: no action needed")
            st.caption(f"Customers scoring ≥ {THRESHOLD:.0%} are flagged. "
                       "The score is a ranking signal, not a calibrated probability.")
        with m2:
            sv = explain_one(row)
            if sv is not None:
                st.markdown("**Why this score?** Red bars push risk up, blue bars push it down.")
                fig = plt.figure()
                shap.plots.waterfall(sv, max_display=10, show=False)
                st.pyplot(plt.gcf(), clear_figure=True)
                plt.close("all")

# ---------- Batch ----------
with tab_batch:
    st.write("Upload a CSV with the same columns as the Telco dataset "
             "(`customerID` and `Churn` are optional).")
    up = st.file_uploader("Customer CSV", type="csv")
    if up is not None:
        data = pd.read_csv(up)
        missing = [c for c in FEATURES if c not in data.columns]
        if missing:
            st.error(f"Missing columns: {', '.join(missing)}")
        else:
            data["churn_score"] = predict(data).round(3)
            data["flag_for_retention"] = data["churn_score"] >= THRESHOLD
            out = data.sort_values("churn_score", ascending=False)
            n = int(out["flag_for_retention"].sum())
            st.metric("Customers flagged", f"{n} of {len(out)}")
            show = (["customerID"] if "customerID" in out else []) + \
                   ["churn_score", "flag_for_retention", "Contract", "tenure", "MonthlyCharges"]
            st.dataframe(out[show], use_container_width=True, hide_index=True)
            st.download_button("Download predictions", out.to_csv(index=False),
                               "churn_predictions.csv", "text/csv")

# ---------- About ----------
with tab_about:
    st.markdown(f"""
**What it does:** scores how likely a telecom customer is to cancel, so a retention team can
contact the riskiest customers first.

**How it was built**
- Train / validation / test split (60/20/20); test set used once
- scikit-learn `Pipeline` (one-hot encoding + model)
- Models compared with 5-fold CV; XGBoost tuned with Optuna on PR-AUC
- Threshold ({THRESHOLD:.2f}) chosen on the validation set by minimising retention-campaign cost
- Explanations with SHAP; experiments tracked with MLflow

**Main churn drivers:** month-to-month contracts, short tenure, high monthly charges,
fibre optic internet, no online security / tech support, electronic check payments.
""")
