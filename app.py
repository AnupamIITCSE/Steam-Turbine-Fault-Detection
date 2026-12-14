"""
Streamlit web app: Steam Turbine Fault Detection (SVM and Random Forest)

Run with:   streamlit run app.py
Needs:      steam_turbine_sensor_data.csv in the same folder (SYNTHETIC data).
"""

import logging
import os

import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("turbine_app")

DATA_FILE = "steam_turbine_sensor_data.csv"
CHECKPOINT_DIR = "checkpoints"
RANDOM_SEED = 42
FEATURES = ["rpm", "vibration_mm_s", "bearing_temp_c", "steam_pressure_bar"]
LABELS = {"rpm": "Speed (RPM)", "vibration_mm_s": "Vibration (mm/s RMS)",
          "bearing_temp_c": "Bearing temperature (°C)", "steam_pressure_bar": "Steam pressure (bar)"}
LIKELY_CAUSE = {
    ("vibration_mm_s", "high"): "possible rotor imbalance / misalignment",
    ("bearing_temp_c", "high"): "possible bearing lubrication problem",
    ("steam_pressure_bar", "low"): "possible steam supply problem",
    ("steam_pressure_bar", "high"): "steam pressure above normal band",
    ("rpm", "high"): "possible overspeed / governor problem",
    ("rpm", "low"): "possible underspeed / governor problem",
}


# ---------- Data and models (cached so they load only once) ----------

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_FILE)
    logger.info("Loaded %d rows", len(df))
    return df


def build_models():
    """Pipelines with the best settings found in the notebook's grid search."""
    svm = Pipeline([("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("model", SVC(kernel="rbf", C=1, gamma="scale", probability=True,
                                  class_weight="balanced", random_state=RANDOM_SEED))])
    rf = Pipeline([("imputer", SimpleImputer(strategy="median")),
                   ("model", RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                    random_state=RANDOM_SEED, n_jobs=-1))])
    return {"Random Forest": rf, "SVM": svm}


@st.cache_resource
def train_models():
    """Train both models, or load them from a checkpoint saved by an earlier run of the app."""
    df = load_data()
    X = df[FEATURES]
    y = (df["condition"] == "Fault").astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_SEED)

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    models, metrics = {}, []
    for name, pipe in build_models().items():
        path = os.path.join(CHECKPOINT_DIR, f"app_{name.replace(' ', '_').lower()}_sklearn{sklearn.__version__}.joblib")
        if os.path.exists(path):
            logger.info("Loading %s from %s", name, path)
            pipe = joblib.load(path)
        else:
            logger.info("Training %s", name)
            pipe.fit(X_train, y_train)
            joblib.dump(pipe, path)
        models[name] = pipe

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        metrics.append({"Model": name,
                        "Recall (faults caught)": recall_score(y_test, y_pred),
                        "Precision": precision_score(y_test, y_pred),
                        "F1": f1_score(y_test, y_pred),
                        "ROC-AUC": roc_auc_score(y_test, y_prob),
                        "Missed faults": int(fn), "False alarms": int(fp)})

    # Normal operating band from healthy training rows: median +/- 3 x robust spread
    normal = X_train[y_train == 0]
    median = normal.median()
    mad = (normal - median).abs().median() * 1.4826
    bands = pd.DataFrame({"lower": median - 3 * mad, "median": median, "upper": median + 3 * mad})
    return models, pd.DataFrame(metrics).set_index("Model"), bands


def sensor_flags(row, bands):
    """List sensors outside their normal band, with the likely cause."""
    flags = []
    for col in FEATURES:
        value = row[col]
        if pd.isna(value):
            flags.append(f"{LABELS[col]}: reading missing - check sensor")
        elif value > bands.loc[col, "upper"]:
            flags.append(f"{LABELS[col]} = {value:g} is HIGH (normal up to {bands.loc[col, 'upper']:.1f}) → "
                         f"{LIKELY_CAUSE.get((col, 'high'), 'check')}")
        elif value < bands.loc[col, "lower"]:
            flags.append(f"{LABELS[col]} = {value:g} is LOW (normal from {bands.loc[col, 'lower']:.1f}) → "
                         f"{LIKELY_CAUSE.get((col, 'low'), 'check')}")
    return flags


# ---------- Page ----------

st.set_page_config(page_title="Steam Turbine Fault Detection", page_icon="⚙️", layout="wide")
st.title("⚙️ Steam Turbine Fault Detection")
st.caption("SVM and Random Forest trained on a **synthetic** dataset, for training purposes only. "
           "The normal bands are not real plant limits.")

if not os.path.exists(DATA_FILE):
    st.error(f"'{DATA_FILE}' not found. Run `python generate_dataset.py` in this folder first.")
    st.stop()

with st.spinner("Loading models..."):
    models, metrics, bands = train_models()

model_name = st.sidebar.radio("Model", list(models.keys()))
threshold = st.sidebar.slider("Fault alarm threshold (probability)", 0.05, 0.95, 0.50, 0.05,
                              help="Lower = catch more faults but more false alarms.")
model = models[model_name]

tab_single, tab_batch, tab_perf = st.tabs(["🔍 Check one reading", "📄 Check a CSV file", "📊 Model performance"])

# --- Tab 1: single reading ---
with tab_single:
    st.subheader("Enter the current sensor readings")
    c1, c2, c3, c4 = st.columns(4)
    reading = {
        "rpm": c1.number_input(LABELS["rpm"], 2800.0, 3200.0, 3000.0, 1.0),
        "vibration_mm_s": c2.number_input(LABELS["vibration_mm_s"], 0.0, 20.0, 2.2, 0.1),
        "bearing_temp_c": c3.number_input(LABELS["bearing_temp_c"], 30.0, 130.0, 78.0, 0.5),
        "steam_pressure_bar": c4.number_input(LABELS["steam_pressure_bar"], 50.0, 200.0, 140.0, 1.0),
    }
    row = pd.DataFrame([reading])[FEATURES]
    prob = model.predict_proba(row)[0, 1]
    is_fault = prob >= threshold
    logger.info("Single check with %s: prob=%.3f", model_name, prob)

    m1, m2 = st.columns([1, 2])
    m1.metric("Condition", "FAULT" if is_fault else "NORMAL")
    m1.metric("Fault probability", f"{prob:.1%}")
    with m2:
        flags = sensor_flags(reading, bands)
        if is_fault:
            st.error("Abnormal turbine condition detected.")
        else:
            st.success("Turbine condition looks normal.")
        if flags:
            st.markdown("**Sensors outside the normal band:**")
            for f in flags:
                st.markdown(f"- {f}")
        elif is_fault:
            st.info("No single sensor is out of band; the combination of readings looks abnormal.")

    st.markdown("**Normal operating band** (learned from healthy training data)")
    st.dataframe(bands.rename(index=LABELS).round(2), width="stretch")

# --- Tab 2: batch CSV ---
with tab_batch:
    st.subheader("Upload readings")
    st.write("The CSV needs these columns: " + ", ".join(f"`{c}`" for c in FEATURES))
    uploaded = st.file_uploader("CSV file", type="csv")
    use_sample = st.checkbox("Or use 200 rows from the sample dataset")

    batch = None
    if uploaded is not None:
        batch = pd.read_csv(uploaded)
    elif use_sample:
        batch = load_data().sample(200, random_state=1).reset_index(drop=True)

    if batch is not None:
        missing_cols = [c for c in FEATURES if c not in batch.columns]
        if missing_cols:
            st.error(f"Missing columns: {missing_cols}")
        else:
            out = batch.copy()
            out["fault_probability"] = model.predict_proba(out[FEATURES])[:, 1].round(3)
            out["predicted_condition"] = np.where(out["fault_probability"] >= threshold, "Fault", "Normal")
            out["abnormal_sensors"] = [
                "; ".join(sensor_flags(r, bands)) for _, r in out[FEATURES].iterrows()]
            logger.info("Batch check: %d rows, %d faults", len(out), (out["predicted_condition"] == "Fault").sum())

            n_fault = int((out["predicted_condition"] == "Fault").sum())
            st.metric("Rows predicted as Fault", f"{n_fault} of {len(out)}")
            show_faults = st.checkbox("Show only Fault rows", value=True)
            view = out[out["predicted_condition"] == "Fault"] if show_faults else out
            st.dataframe(view, width="stretch")
            st.download_button("Download results as CSV", out.to_csv(index=False),
                               "turbine_predictions.csv", "text/csv")

# --- Tab 3: performance ---
with tab_perf:
    st.subheader("Test-set performance (1,000 held-out rows, threshold 0.5)")
    st.dataframe(metrics.round(3), width="stretch")
    st.markdown("- **Recall**: share of real faults caught; a missed fault is the costly error.\n"
                "- **Precision**: share of alarms that were real faults.\n"
                "- Scores are high because the data is synthetic; expect lower scores on real plant data.")
