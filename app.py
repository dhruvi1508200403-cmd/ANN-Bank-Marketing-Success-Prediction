import os
import pickle

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

st.set_page_config(page_title="Term Deposit Predictor", layout="wide")

# ---------------------------------------------------------------------------
# CONFIG — adjust these if your filenames / dropped columns differ
# ---------------------------------------------------------------------------
MODEL_PATH = "model.h5"
SCALER_PATH = "scaler.pkl"

LABEL_ENCODER_FILES = {
    "default": "label_encoder_default.pkl",
    "housing": "label_encoder_housing.pkl",
    "loan": "label_encoder_loan.pkl",
}
# deposit is the target — only needed to turn 0/1 predictions back into yes/no
TARGET_LABEL_ENCODER_FILE = "label_encoder_deposit.pkl"

ONEHOT_ENCODER_FILES = {
    "job": "one_hot_encoder_job.pkl",
    "marital": "one_hot_encoder_marital.pkl",
    "education": "one_hot_encoder_education.pkl",
    "contact": "one_hot_encoder_contact.pkl",
    "month": "one_hot_encoder_month.pkl",
    "poutcome": "one_hot_encoder_poutcome.pkl",  # adjust if your filename differs
}

# columns you dropped after dummy-encoding because they're the redundant
# "all zeros" reference category, plus columns dropped outright
DROP_COLUMNS = [
    "duration",
    "poutcome_other",
    "education_unknown",
    "job_unknown",
    "day",
    "month_jan",
]

NUMERIC_COLUMNS = ["age", "balance", "campaign", "pdays", "previous"]


# ---------------------------------------------------------------------------
# LOADERS (cached so the app doesn't reload pickles on every interaction)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


@st.cache_resource
def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


@st.cache_resource
def load_all_artifacts():
    model = load_model()
    scaler = load_pickle(SCALER_PATH)
    label_encoders = {
        col: load_pickle(path) for col, path in LABEL_ENCODER_FILES.items()
    }
    onehot_encoders = {
        col: load_pickle(path) for col, path in ONEHOT_ENCODER_FILES.items()
    }
    target_encoder = None
    if os.path.exists(TARGET_LABEL_ENCODER_FILE):
        target_encoder = load_pickle(TARGET_LABEL_ENCODER_FILE)
    return model, scaler, label_encoders, onehot_encoders, target_encoder


def onehot_categories(encoder):
    """Works whether it's a fitted sklearn OneHotEncoder or a plain list."""
    try:
        return list(encoder.categories_[0])
    except AttributeError:
        return list(encoder)


# ---------------------------------------------------------------------------
# PREPROCESSING
# ---------------------------------------------------------------------------
def build_input_row(raw, label_encoders, onehot_encoders):
    """raw: dict of form values -> single-row model-ready DataFrame."""
    row = {}

    # numeric passthrough
    for col in NUMERIC_COLUMNS:
        row[col] = raw[col]

    # binary label-encoded columns
    for col, encoder in label_encoders.items():
        row[col] = encoder.transform([raw[col]])[0]

    df = pd.DataFrame([row])

    # multi-category one-hot columns
    onehot_frames = [df]
    for col, encoder in onehot_encoders.items():
        try:
            encoded = encoder.transform([[raw[col]]])
            if hasattr(encoded, "toarray"):
                encoded = encoded.toarray()
            colnames = encoder.get_feature_names_out([col])
        except AttributeError:
            # fallback: encoder is just a category list, build dummies manually
            cats = onehot_categories(encoder)
            encoded = np.array([[1.0 if raw[col] == c else 0.0 for c in cats]])
            colnames = [f"{col}_{c}" for c in cats]
        onehot_frames.append(pd.DataFrame(encoded, columns=colnames))

    full = pd.concat(onehot_frames, axis=1)

    # drop the redundant reference dummy columns (and any raw cols you dropped)
    full = full.drop(columns=[c for c in DROP_COLUMNS if c in full.columns], errors="ignore")

    return full


def align_to_scaler(df, scaler):
    """Reorder / fill columns to exactly match what the scaler was fit on."""
    expected = getattr(scaler, "feature_names_in_", None)
    if expected is None:
        st.warning(
            "Your scaler doesn't expose `feature_names_in_` (it may have been "
            "fit on a NumPy array instead of a DataFrame), so I can't verify "
            "column order automatically. Predictions may be wrong if the "
            "order below doesn't match training. Current columns:\n\n"
            f"{list(df.columns)}"
        )
        return df

    missing = [c for c in expected if c not in df.columns]
    extra = [c for c in df.columns if c not in expected]
    if missing:
        st.error(f"Missing columns the scaler expects: {missing}")
        st.stop()
    if extra:
        df = df.drop(columns=extra)

    return df[list(expected)]


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.title("💰 Term Deposit Subscription Predictor")

try:
    model, scaler, label_encoders, onehot_encoders, target_encoder = load_all_artifacts()
except FileNotFoundError as e:
    st.error(
        f"Couldn't find a required file: {e}. Make sure app.py sits in the "
        "same folder as your .pkl / .h5 files, or update the paths at the "
        "top of the script."
    )
    st.stop()

st.subheader("Enter Customer Details")

c1, c2, c3 = st.columns(3)
with c1:
    age = st.slider("Age", 18, 95, 40)
    job = st.selectbox("Job", onehot_categories(onehot_encoders["job"]))
    marital = st.selectbox("Marital Status", onehot_categories(onehot_encoders["marital"]))
    education = st.selectbox("Education", onehot_categories(onehot_encoders["education"]))

with c2:
    default = st.selectbox("Has Credit in Default?", label_encoders["default"].classes_)
    balance = st.number_input("Account Balance", value=0, step=100)
    housing = st.selectbox("Has Housing Loan?", label_encoders["housing"].classes_)
    loan = st.selectbox("Has Personal Loan?", label_encoders["loan"].classes_)

with c3:
    contact = st.selectbox("Contact Type", onehot_categories(onehot_encoders["contact"]))
    month = st.selectbox("Last Contact Month", onehot_categories(onehot_encoders["month"]))
    campaign = st.number_input("Number of Contacts (this campaign)", min_value=1, value=1)
    pdays = st.number_input("Days Since Last Contact (-1 = never)", value=-1, step=1)
    previous = st.number_input("Number of Previous Contacts", min_value=0, value=0)
    poutcome = st.selectbox("Previous Campaign Outcome", onehot_categories(onehot_encoders["poutcome"]))

st.caption(
    "Note: `duration` and `day` were dropped from training (duration leaks "
    "the outcome; day wasn't used), so they aren't collected here."
)

if st.button("Predict", type="primary"):
    raw = {
        "age": age, "job": job, "marital": marital, "education": education,
        "default": default, "balance": balance, "housing": housing, "loan": loan,
        "contact": contact, "month": month, "campaign": campaign, "pdays": pdays,
        "previous": previous, "poutcome": poutcome,
    }

    input_df = build_input_row(raw, label_encoders, onehot_encoders)
    input_df = align_to_scaler(input_df, scaler)

    with st.expander("Model input row (after encoding, before scaling)"):
        st.dataframe(input_df)

    scaled = scaler.transform(input_df)
    prediction = model.predict(scaled)
    prob = float(prediction[0][0])

    st.metric("Subscription Probability", f"{prob:.2%}")

    label = "yes" if prob > 0.5 else "no"
    if target_encoder is not None:
        try:
            label = target_encoder.inverse_transform([1 if prob > 0.5 else 0])[0]
        except Exception:
            pass

    if prob > 0.5:
        st.success(f"Likely to subscribe to a term deposit ({label}) — probability {prob:.2%}")
    else:
        st.info(f"Unlikely to subscribe to a term deposit ({label}) — probability {prob:.2%}")