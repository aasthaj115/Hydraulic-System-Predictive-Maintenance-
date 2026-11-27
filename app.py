from pathlib import Path
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split


# ============================================================
# 1. PAGE CONFIGURATION AND PROJECT PATHS
# ============================================================

st.set_page_config(
    page_title="Hydraulic System Predictive Maintenance",
    page_icon="⚙️",
    layout="wide",
)


# Professional dashboard styling: deep navy, teal accents, soft panels.
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root {
        --ink: #17263c;
        --muted: #64748b;
        --teal: #0f9d91;
        --teal-dark: #087f78;
        --panel: #ffffff;
        --line: #e5edf2;
    }

    .stApp {
        background:
          radial-gradient(circle at 90% 0%, rgba(15,157,145,.08), transparent 28rem),
          linear-gradient(180deg, #f5f8fb 0%, #f8fafc 55%, #f3f7f9 100%);
        color: var(--ink);
        font-family: 'DM Sans', sans-serif;
    }

    h1, h2, h3 {
        font-family: 'Space Grotesk', sans-serif !important;
        color: #17263c !important;
        letter-spacing: -0.025em;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #14263d 0%, #1b3850 100%);
        border-right: 1px solid rgba(255,255,255,.08);
    }
    [data-testid="stSidebar"] * {
        color: #edf7f8 !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        background: rgba(255,255,255,.045);
        border-radius: 9px;
        padding: 7px 10px;
        margin: 3px 0;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background: rgba(15,157,145,.24);
    }

    .hero {
        background: linear-gradient(115deg, #14263d 0%, #1b4558 62%, #087f78 100%);
        padding: 1.55rem 1.8rem;
        border-radius: 18px;
        color: white;
        margin: .25rem 0 1.35rem 0;
        box-shadow: 0 12px 30px rgba(20,38,61,.13);
        border: 1px solid rgba(255,255,255,.12);
    }
    .hero h1 {
        color: white !important;
        font-size: 2rem !important;
        margin: .15rem 0 .35rem 0 !important;
    }
    .hero p {
        color: rgba(245,252,253,.84);
        margin: 0;
        font-size: .98rem;
    }
    .eyebrow {
        color: #8de4d8;
        font-size: .72rem;
        font-weight: 700;
        letter-spacing: .14em;
        text-transform: uppercase;
    }
    .section-kicker {
        color: #0b8f86;
        font-size: .72rem;
        font-weight: 700;
        letter-spacing: .12em;
        text-transform: uppercase;
        margin-bottom: -.35rem;
    }
    div[data-testid="stMetric"] {
        background: rgba(255,255,255,.92);
        border: 1px solid var(--line);
        padding: 15px 17px;
        border-radius: 14px;
        box-shadow: 0 4px 14px rgba(24,48,72,.045);
    }
    div[data-testid="stMetricLabel"] {
        color: #64748b !important;
        font-weight: 600;
    }
    div[data-testid="stMetricValue"] {
        color: #17263c !important;
        font-family: 'Space Grotesk', sans-serif;
    }
    div[data-testid="stDataFrame"], div[data-testid="stTable"] {
        border: 1px solid var(--line);
        border-radius: 12px;
        overflow: hidden;
        background: white;
    }
    .info-card {
        background: white;
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 1rem 1.1rem;
        box-shadow: 0 4px 14px rgba(24,48,72,.04);
        min-height: 105px;
    }
    .info-card .card-label {
        color: #64748b;
        font-size: .78rem;
        font-weight: 600;
        margin-bottom: .35rem;
    }
    .info-card .card-value {
        color: #17263c;
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.35rem;
        font-weight: 700;
    }
    .info-card .card-note {
        color: #7b8b9d;
        font-size: .75rem;
        margin-top: .2rem;
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(100deg, #087f78, #10a89a);
        border: 0;
        border-radius: 10px;
        font-weight: 700;
        padding: .58rem 1rem;
        box-shadow: 0 5px 14px rgba(8,127,120,.18);
    }
    .stButton > button[kind="primary"]:hover {
        background: #076e69;
        border: 0;
    }
    .stAlert {
        border-radius: 11px;
    }
    hr {
        border-color: #e3ebf0 !important;
    }

    /* ---------- Metric cards (Dashboard) ---------- */
    div[data-testid="stMetric"] {
        border-left: 5px solid #0f9d91;
        background: #ffffff;
    }
    div[data-testid="stMetricLabel"],
    div[data-testid="stMetricLabel"] * {
        color: #0b7a72 !important;      /* teal label */
        font-weight: 700 !important;
    }
    div[data-testid="stMetricValue"],
    div[data-testid="stMetricValue"] * {
        color: #0d2b45 !important;      /* dark navy value */
    }

    /* Make sure the metric label text is fully visible (no fading) */
    [data-testid="stMetric"] [data-testid="stMetricLabel"],
    [data-testid="stMetric"] [data-testid="stMetricLabel"] div,
    [data-testid="stMetric"] [data-testid="stMetricLabel"] p,
    [data-testid="stMetric"] [data-testid="stMetricLabel"] span,
    [data-testid="stMetric"] [data-testid="stMetricLabel"] label {
        color: #0b7a72 !important;
        -webkit-text-fill-color: #0b7a72 !important;
        opacity: 1 !important;
        font-weight: 700 !important;
        font-size: 0.95rem !important;
    }

    /* ---------- Widget instruction labels (main area only, not sidebar) ---------- */
    [data-testid="stMain"] [data-testid="stWidgetLabel"],
    [data-testid="stMain"] [data-testid="stWidgetLabel"] * {
        color: #b45309 !important;      /* amber so the instruction stands out */
        font-weight: 700 !important;
    }

    /* ---------- Selectbox and number input ---------- */
    [data-testid="stMain"] div[data-baseweb="select"] > div,
    [data-testid="stMain"] div[data-baseweb="input"] > div {
        background: #ffffff !important;
        border: 1.5px solid #0f9d91 !important;
        border-radius: 10px !important;
    }
    [data-testid="stMain"] div[data-baseweb="select"] *,
    [data-testid="stMain"] div[data-baseweb="input"] input {
        color: #17263c !important;
        -webkit-text-fill-color: #17263c !important;
    }

    /* Dropdown options (rendered in a popup outside the main area) */
    ul[role="listbox"] li {
        color: #17263c !important;
        background: #ffffff !important;
    }
    ul[role="listbox"] li:hover {
        background: #e6f6f4 !important;
    }

    footer {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)

PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "predictive_maintenance_dataset.csv"
MODELS_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"

TARGET_COLUMNS = [
    "cooler_fault",
    "valve_fault",
    "pump_fault",
    "accumulator_fault",
]

TARGET_LABELS = {
    "cooler_fault": "Cooler",
    "valve_fault": "Valve",
    "pump_fault": "Pump",
    "accumulator_fault": "Accumulator",
}

# Columns that should not be used as model inputs because they are
# identifiers, target labels, or target-derived information.
EXCLUDED_COLUMNS = [
    "cycle",
    "operating_hours",
    "cooler_condition_pct",
    "valve_condition_pct",
    "pump_leakage_level",
    "accumulator_pressure_bar",
    "num_faulty_components",
] + TARGET_COLUMNS

# Saved-model settings.
# If a saved model file is missing for a component, the app can train that
# one model as a backup so the dashboard still works. Set this to False if
# you want the app to use ONLY the models saved by the notebook.
ALLOW_TRAINING_FALLBACK = True
MODEL_EXTENSIONS = {".joblib", ".pkl", ".pickle"}


# ============================================================
# 2. HEADER AND NAVIGATION
# ============================================================

st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">Industrial intelligence • Predictive maintenance</div>
      <h1>Hydraulic System Monitor</h1>
      <p>Condition insights, machine-learning evaluation and component fault prediction</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.sidebar.markdown("## ⚙️ HYDRAULIC AI")
st.sidebar.caption("CONDITION MONITORING CONSOLE")

page = st.sidebar.radio(
    "PROJECT NAVIGATION",
    [
        "Dashboard",
        "Dataset Analysis",
        "Preprocessing",
        "Exploratory Data Analysis",
        "Model Training & Evaluation",
        "Fault Prediction",
    ],
)

st.sidebar.markdown("---")
st.sidebar.markdown("**PROJECT**  \nHydraulic System Condition Monitoring")
st.sidebar.markdown("**MODEL**  \nRandom Forest Classifier")
st.sidebar.caption("Academic ML project • Demo environment")


# ============================================================
# 3. LOAD DATASET
# ============================================================

@st.cache_data
def load_dataset(csv_path: str) -> pd.DataFrame:
    return pd.read_csv(csv_path)


if not DATA_PATH.exists():
    st.error(
        "Dataset file was not found.\n\n"
        f"Expected location: `{DATA_PATH}`\n\n"
        "Make sure the CSV file is inside the project's `data` folder "
        "and is named `predictive_maintenance_dataset.csv`."
    )
    st.stop()

try:
    original_df = load_dataset(str(DATA_PATH))
except Exception as exc:
    st.error(f"Could not read the dataset: {exc}")
    st.stop()

missing_targets = [col for col in TARGET_COLUMNS if col not in original_df.columns]
if missing_targets:
    st.error(f"These required target columns are missing: {missing_targets}")
    st.stop()

# Remove exact duplicate rows before preparing model data.
data = original_df.drop_duplicates().copy()

# Use only numeric sensor features, excluding IDs, target columns,
# and columns derived from target/component condition information.
candidate_features = [
    col for col in data.columns if col not in EXCLUDED_COLUMNS
]
feature_columns = (
    data[candidate_features]
    .select_dtypes(include=np.number)
    .columns.tolist()
)

if not feature_columns:
    st.error(
        "No numeric sensor features were found after excluding target and "
        "non-feature columns. Check the dataset column names."
    )
    st.stop()

# This X is deliberately defined at app level because the prediction page
# also uses it to select a row.
X = data[feature_columns].copy()

# Keep the processed preview separate from model fitting.
preview_imputer = SimpleImputer(strategy="median")
X_processed = pd.DataFrame(
    preview_imputer.fit_transform(X),
    columns=feature_columns,
    index=X.index,
)


# ============================================================
# 4. LOAD SAVED MODELS AND EVALUATE THEM
# ============================================================
#
# Each component model is loaded from the `models` folder. The file name
# must contain the target name, for example:
#     models/cooler_fault.joblib
#     models/valve_fault_model.pkl
#
# A saved file can be:
#   (a) a dictionary:
#       {"model": ..., "imputer": ..., "feature_columns": [...],
#        "X_test": ..., "y_test": ...}
#       (imputer, feature_columns, X_test and y_test are optional), or
#   (b) a plain scikit-learn model or Pipeline.
#
# If X_test / y_test are not stored in the file, the same 80/20 split
# (random_state=42) that is used elsewhere in this app is recreated to
# calculate the metrics.

def find_model_file(target: str):
    """Return the saved model file whose name contains the target name."""
    if not MODELS_DIR.exists():
        return None

    files = [
        p
        for p in sorted(MODELS_DIR.iterdir())
        if p.is_file()
        and p.suffix.lower() in MODEL_EXTENSIONS
        and "imputer" not in p.stem.lower()
        and "feature" not in p.stem.lower()
    ]

    key = target.lower()
    short_key = key.replace("_fault", "")

    for path in files:
        if key in path.stem.lower():
            return path
    for path in files:
        if short_key in path.stem.lower():
            return path
    return None


def unpack_artifact(obj):
    """Turn a loaded file into a standard dictionary, or None if unusable."""
    info = {
        "model": None,
        "imputer": None,
        "features": None,
        "X_test": None,
        "y_test": None,
    }

    if isinstance(obj, dict):
        for key in ("model", "pipeline", "estimator", "classifier", "clf", "rf"):
            if obj.get(key) is not None:
                info["model"] = obj[key]
                break
        info["imputer"] = obj.get("imputer")
        info["features"] = obj.get("feature_columns") or obj.get("features")
        info["X_test"] = obj.get("X_test")
        info["y_test"] = obj.get("y_test")
    else:
        info["model"] = obj

    if info["model"] is None or not hasattr(info["model"], "predict"):
        return None
    return info


def resolve_features(info, default_features):
    """Find which feature columns a saved model expects."""
    if info["features"]:
        return list(info["features"])
    for obj in (info["imputer"], info["model"]):
        names = getattr(obj, "feature_names_in_", None)
        if names is not None:
            return list(names)
    return list(default_features)


def transform_input(info, frame):
    """Apply the saved imputer (if any) before the model."""
    if info["imputer"] is not None:
        return info["imputer"].transform(frame)
    return frame


def make_split(frame, features, target):
    """80/20 split used for evaluation and for the training fallback."""
    y = pd.to_numeric(frame[target], errors="coerce")
    valid_rows = y.notna()

    X_target = frame.loc[valid_rows, list(features)]
    y_target = y.loc[valid_rows].astype(int)

    if y_target.nunique() < 2:
        return None

    class_counts = y_target.value_counts()
    can_stratify = (
        len(class_counts) > 1
        and class_counts.min() >= 2
        and int(round(len(y_target) * 0.20)) >= len(class_counts)
    )
    stratify_values = y_target if can_stratify else None

    try:
        return train_test_split(
            X_target,
            y_target,
            test_size=0.20,
            random_state=42,
            stratify=stratify_values,
        )
    except ValueError:
        # Fallback for very small or highly imbalanced targets.
        return train_test_split(
            X_target,
            y_target,
            test_size=0.20,
            random_state=42,
        )


def train_fallback_model(frame, features, target):
    """Train one model only when no saved model file exists."""
    split = make_split(frame, features, target)
    if split is None:
        return None

    X_train, X_test, y_train, y_test = split

    imputer = SimpleImputer(strategy="median")
    X_train_imputed = imputer.fit_transform(X_train)

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
    )
    model.fit(X_train_imputed, y_train)

    return {
        "model": model,
        "imputer": imputer,
        "features": list(features),
        "X_test": X_test,
        "y_test": y_test,
    }


def models_signature(models_dir: Path):
    """Changes when a saved model file is added, replaced or removed."""
    if not models_dir.exists():
        return ()
    return tuple(
        (p.name, p.stat().st_mtime_ns)
        for p in sorted(models_dir.iterdir())
        if p.is_file() and p.suffix.lower() in MODEL_EXTENSIONS
    )


@st.cache_resource
def load_models(
    signature: tuple,
    _frame: pd.DataFrame,
    default_features: tuple,
    targets: tuple,
):
    loaded_models = {}
    model_results = {}
    notes = []

    for target in targets:
        label = TARGET_LABELS.get(target, target)
        info = None
        source = ""

        model_path = find_model_file(target)
        if model_path is not None:
            try:
                info = unpack_artifact(joblib.load(model_path))
                if info is None:
                    notes.append(
                        f"{label}: `{model_path.name}` does not contain a usable model."
                    )
                else:
                    source = f"Saved model ({model_path.name})"
            except Exception as exc:
                info = None
                notes.append(f"{label}: could not load `{model_path.name}` ({exc}).")

        if info is not None:
            features = resolve_features(info, default_features)
            missing_cols = [c for c in features if c not in _frame.columns]
            if missing_cols:
                notes.append(
                    f"{label}: saved model expects columns that are not in the "
                    f"dataset: {missing_cols[:5]}"
                )
                info = None

        if info is None and ALLOW_TRAINING_FALLBACK:
            info = train_fallback_model(_frame, default_features, target)
            if info is not None:
                source = "Trained at app start (no saved model found)"

        if info is None:
            continue

        features = resolve_features(info, default_features)

        # ----- Evaluation data -----
        test_source = "Test split saved with the model"
        X_test_in = None
        y_test = None

        if info["X_test"] is not None and info["y_test"] is not None:
            y_test = pd.Series(info["y_test"]).astype(int)
            if isinstance(info["X_test"], pd.DataFrame):
                X_test_in = transform_input(info, info["X_test"][features])
            else:
                # A plain array is assumed to be ready for the model already.
                X_test_in = info["X_test"]
        else:
            split = make_split(_frame, features, target)
            if split is None:
                notes.append(f"{label}: not enough classes to evaluate.")
                continue
            _, X_test_df, _, y_test = split
            X_test_in = transform_input(info, X_test_df)
            test_source = "Recreated 80/20 split (random_state=42)"

        try:
            y_pred = info["model"].predict(X_test_in)
        except Exception as exc:
            notes.append(f"{label}: prediction on the test data failed ({exc}).")
            continue

        loaded_models[target] = {
            "model": info["model"],
            "imputer": info["imputer"],
            "features": features,
            "X_test": X_test_in,
            "y_test": y_test,
            "y_pred": y_pred,
            "source": source,
            "test_source": test_source,
        }

        model_results[target] = {
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(
                y_test, y_pred, zero_division=0
            ),
            "Recall": recall_score(
                y_test, y_pred, zero_division=0
            ),
            "F1 Score": f1_score(
                y_test, y_pred, zero_division=0
            ),
        }

    return loaded_models, model_results, notes


with st.spinner("Loading saved models for the four components..."):
    models, results, load_notes = load_models(
        models_signature(MODELS_DIR),
        data,
        tuple(feature_columns),
        tuple(TARGET_COLUMNS),
    )

for note in load_notes:
    st.warning(note)

if not models:
    st.error(
        "No component model could be loaded. Save the notebook models as "
        "`models/<target>.joblib` (for example `models/cooler_fault.joblib`) "
        "or set ALLOW_TRAINING_FALLBACK = True."
    )
    st.stop()

performance_df = pd.DataFrame(results).T

n_saved = sum(1 for m in models.values() if m["source"].startswith("Saved"))
st.sidebar.caption(f"Models loaded from files: {n_saved} of {len(models)}")


def get_final_estimator(model):
    """Return the last step of a Pipeline, or the model itself."""
    if hasattr(model, "steps"):
        return model.steps[-1][1]
    return model


# ============================================================
# 5. DASHBOARD PAGE
# ============================================================

if page == "Dashboard":
    st.markdown('<div class="section-kicker">Live project snapshot</div>', unsafe_allow_html=True)
    st.header("System Overview")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Records after duplicate removal", f"{len(data):,}")
    c2.metric("Numeric sensor features", len(feature_columns))
    c3.metric("Components monitored", len(models))
    c4.metric("Classifier", "Random Forest")

    st.markdown("---")
    st.subheader("Component Fault Distribution")

    fault_counts = []
    for target in TARGET_COLUMNS:
        if target in data.columns:
            values = pd.to_numeric(data[target], errors="coerce")
            fault_counts.append(
                {
                    "Component": TARGET_LABELS[target],
                    "Fault Records": int((values == 1).sum()),
                }
            )

    fault_chart_df = pd.DataFrame(fault_counts)

    left, right = st.columns(2)
    with left:
        st.bar_chart(
            fault_chart_df.set_index("Component"),
            y="Fault Records",
        )
    with right:
        st.dataframe(fault_chart_df, use_container_width=True)

    st.subheader("Model Performance")
    st.caption(
        "Metrics below are calculated for the saved models on their test data."
    )
    st.dataframe(
        performance_df.style.format("{:.2%}"),
        use_container_width=True,
    )


# ============================================================
# 6. DATASET ANALYSIS PAGE
# ============================================================

elif page == "Dataset Analysis":
    st.markdown('<div class="section-kicker">Know your data</div>', unsafe_allow_html=True)
    st.header("Dataset Analysis")

    st.subheader("Dataset Preview")
    st.dataframe(data.head(10), use_container_width=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Rows after cleaning", f"{data.shape[0]:,}")
    c2.metric("Columns", data.shape[1])
    c3.metric("Duplicate rows removed", int(original_df.duplicated().sum()))

    st.subheader("Column Names")
    st.write(data.columns.tolist())

    st.subheader("Statistical Summary")
    st.dataframe(data.describe(include="all"), use_container_width=True)

    st.subheader("Missing Values")
    missing_df = (
        data.isna()
        .sum()
        .rename("Missing Values")
        .reset_index()
        .rename(columns={"index": "Column"})
    )
    st.dataframe(missing_df, use_container_width=True)


# ============================================================
# 7. PREPROCESSING PAGE
# ============================================================

elif page == "Preprocessing":
    st.markdown('<div class="section-kicker">Data preparation pipeline</div>', unsafe_allow_html=True)
    st.header("Data Preprocessing")

    st.markdown(
        """
        The dashboard applies the following preparation steps:

        1. Reads the CSV dataset from the project's `data` folder.
        2. Removes exact duplicate rows.
        3. Excludes identifiers, target columns, and target-derived columns
           from the model input features.
        4. Selects numeric sensor features.
        5. Handles missing feature values using median imputation.
        6. Splits each target into training and testing subsets.
        7. Fits the imputer on training data and applies it to test data.
        """
    )

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Input Features")
        st.write(feature_columns)
    with c2:
        st.subheader("Prediction Targets")
        st.write([TARGET_LABELS[t] for t in TARGET_COLUMNS])

    st.subheader("Imputed Feature Preview")
    st.dataframe(X_processed.head(10), use_container_width=True)

    st.success(
        f"Preprocessing preview completed: {len(data)} rows and "
        f"{len(feature_columns)} numeric input features."
    )


# ============================================================
# 8. EXPLORATORY DATA ANALYSIS PAGE
# ============================================================

elif page == "Exploratory Data Analysis":
    st.markdown('<div class="section-kicker">Patterns & relationships</div>', unsafe_allow_html=True)
    st.header("Exploratory Data Analysis")

    selected_target = st.selectbox(
        "Select component target",
        TARGET_COLUMNS,
        format_func=lambda value: TARGET_LABELS[value],
    )

    st.subheader("Fault / Normal Class Distribution")
    fig, ax = plt.subplots()
    sns.countplot(
        x=pd.to_numeric(data[selected_target], errors="coerce"),
        ax=ax,
    )
    ax.set_xlabel("Class (0 = Normal, 1 = Fault)")
    ax.set_ylabel("Number of records")
    ax.set_title(f"{TARGET_LABELS[selected_target]} class distribution")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Sensor Feature Correlation")
    correlation = data[feature_columns].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(correlation, cmap="coolwarm", ax=ax)
    ax.set_title("Correlation Between Numeric Sensor Features")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Sensor Feature Distribution")
    selected_feature = st.selectbox(
        "Select a sensor feature",
        feature_columns,
    )
    fig, ax = plt.subplots()
    sns.histplot(data[selected_feature].dropna(), kde=True, ax=ax)
    ax.set_title(f"Distribution of {selected_feature}")
    ax.set_xlabel(selected_feature)
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Sensor Feature vs Component Condition")
    fig, ax = plt.subplots()
    sns.boxplot(
        x=pd.to_numeric(data[selected_target], errors="coerce"),
        y=data[selected_feature],
        ax=ax,
    )
    ax.set_title(
        f"{selected_feature} vs {TARGET_LABELS[selected_target]} condition"
    )
    ax.set_xlabel("Class (0 = Normal, 1 = Fault)")
    st.pyplot(fig)
    plt.close(fig)


# ============================================================
# 9. MODEL TRAINING AND EVALUATION PAGE
# ============================================================

elif page == "Model Training & Evaluation":
    st.markdown('<div class="section-kicker">Classifier performance</div>', unsafe_allow_html=True)
    st.header("Model Training & Evaluation")
    st.write(
        "A separate Random Forest Classifier is used for each component "
        "fault target. The models saved by the notebook are loaded from the "
        "`models` folder instead of being retrained every time the app starts."
    )

    st.subheader("Model Sources")
    source_df = pd.DataFrame(
        [
            {
                "Component": TARGET_LABELS.get(t, t),
                "Model": info["source"],
                "Evaluation data": info["test_source"],
                "Input features": len(info["features"]),
            }
            for t, info in models.items()
        ]
    )
    st.dataframe(source_df, use_container_width=True)

    st.subheader("Performance Metrics")
    st.dataframe(
        performance_df.style.format("{:.4f}"),
        use_container_width=True,
    )

    selected_target = st.selectbox(
        "Select component model",
        list(models.keys()),
        format_func=lambda value: TARGET_LABELS.get(value, value),
        key="evaluation_target",
    )

    selected_model_info = models[selected_target]
    y_test = selected_model_info["y_test"]
    y_pred = selected_model_info["y_pred"]

    st.subheader("Confusion Matrix")
    labels = sorted(pd.Series(y_test).unique().tolist())
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    fig, ax = plt.subplots()
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Classification Report")
    report = classification_report(
        y_test,
        y_pred,
        output_dict=True,
        zero_division=0,
    )
    st.dataframe(
        pd.DataFrame(report).T,
        use_container_width=True,
    )

    st.subheader("Top 10 Feature Importances")
    selected_rf = get_final_estimator(selected_model_info["model"])
    model_features = selected_model_info["features"]

    if hasattr(selected_rf, "feature_importances_") and len(
        selected_rf.feature_importances_
    ) == len(model_features):
        importance_df = pd.DataFrame(
            {
                "Feature": model_features,
                "Importance": selected_rf.feature_importances_,
            }
        ).sort_values("Importance", ascending=False)

        fig, ax = plt.subplots(figsize=(10, 6))
        sns.barplot(
            data=importance_df.head(10),
            x="Importance",
            y="Feature",
            ax=ax,
        )
        ax.set_title("Top 10 Important Sensor Features")
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info("Feature importances are not available for this saved model.")


# ============================================================
# 10. FAULT PREDICTION PAGE
# ============================================================

elif page == "Fault Prediction":
    st.markdown('<div class="section-kicker">Interactive inference</div>', unsafe_allow_html=True)
    st.header("Fault Prediction")
    st.write(
        "Choose a row from the dataset to demonstrate predictions for "
        "the available hydraulic system component models."
    )

    record_number = st.number_input(
        "Select dataset record number",
        min_value=0,
        max_value=len(X) - 1,
        value=0,
        step=1,
    )

    # X is defined globally above, so this page can access it.
    selected_record = X.iloc[[int(record_number)]]

    st.subheader("Selected Sensor Readings")
    st.dataframe(selected_record, use_container_width=True)

    if st.button("Predict Component Conditions", type="primary"):
        prediction_rows = []

        for target, model_info in models.items():
            model = model_info["model"]

            # Each saved model gets exactly the features it was trained on.
            record_for_model = data.loc[
                selected_record.index, model_info["features"]
            ]
            input_ready = transform_input(model_info, record_for_model)
            prediction = int(model.predict(input_ready)[0])

            classes = list(getattr(model, "classes_", []))
            if hasattr(model, "predict_proba") and 1 in classes:
                probabilities = model.predict_proba(input_ready)[0]
                fault_probability = float(probabilities[classes.index(1)])
            else:
                fault_probability = 1.0 if prediction == 1 else 0.0

            if fault_probability < 0.30:
                risk_level = "Low"
            elif fault_probability < 0.70:
                risk_level = "Medium"
            else:
                risk_level = "High"

            prediction_rows.append(
                {
                    "Component": TARGET_LABELS.get(target, target),
                    "Predicted Condition": (
                        "Fault Detected" if prediction == 1 else "Normal"
                    ),
                    "Fault Probability": fault_probability,
                    "Risk Level": risk_level,
                }
            )

        prediction_df = pd.DataFrame(prediction_rows)

        st.subheader("Prediction Results")
        st.dataframe(
            prediction_df.style.format(
                {"Fault Probability": "{:.2%}"}
            ),
            use_container_width=True,
        )

        for row in prediction_rows:
            st.markdown("---")
            st.subheader(row["Component"])

            if row["Predicted Condition"] == "Fault Detected":
                st.warning(
                    f"{row['Predicted Condition']} | "
                    f"Risk level: {row['Risk Level']}"
                )
            else:
                st.success(
                    f"{row['Predicted Condition']} | "
                    f"Risk level: {row['Risk Level']}"
                )

            st.progress(row["Fault Probability"])
            st.write(
                f"Estimated fault probability: "
                f"{row['Fault Probability']:.2%}"
            )

        st.caption(
            "Demonstration estimates for the selected dataset row only. "
            "They are not a real-time industrial safety diagnosis."
        )


# ============================================================
# 11. FOOTER
# ============================================================

st.markdown("---")
st.caption(
    "Hydraulic System Predictive Maintenance | "
    "Machine Learning Project"
)
