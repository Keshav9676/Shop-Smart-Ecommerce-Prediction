import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    f1_score,
    accuracy_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix
)

# ---------------------------------------------------------
# Page configuration
# ---------------------------------------------------------
st.set_page_config(
    page_title="ShopSmart | Purchase Prediction",
    page_icon="🛍️",
    layout="wide"
)

st.title("🛍️ ShopSmart – E-Commerce Purchase Prediction")
st.write(
    "Predict whether a website visitor is likely to make a purchase "
    "based on their browsing session information."
)

DATA_PATH = "shop_smart_ecommerce.csv"
TARGET = "Revenue"

NUMERIC_FEATURES = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "Weekend"
]

CATEGORICAL_FEATURES = ["Month", "VisitorType"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

FEATURE_HELP = {
    "Administrative": "Number of administrative pages visited.",
    "Administrative_Duration": "Time spent on administrative pages (seconds).",
    "Informational": "Number of informational pages visited.",
    "Informational_Duration": "Time spent on informational pages (seconds).",
    "ProductRelated": "Number of product-related pages visited.",
    "ProductRelated_Duration": "Time spent on product-related pages (seconds).",
    "BounceRates": "Bounce rate for the session (usually between 0 and 0.2).",
    "ExitRates": "Exit rate for the session (usually between 0 and 0.2).",
    "PageValues": "Page value associated with the session.",
    "SpecialDay": "Closeness of the visit date to a special day (0 to 1).",
    "OperatingSystems": "Operating system category code.",
    "Browser": "Browser category code.",
    "Region": "Visitor region category code.",
    "TrafficType": "Traffic source category code."
}


def normalize_boolean_column(series):
    """Convert common boolean representations to 0/1."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype(int)

    if pd.api.types.is_numeric_dtype(series):
        return series.astype(int)

    mapping = {
        "true": 1, "1": 1, "yes": 1,
        "false": 0, "0": 0, "no": 0
    }
    converted = series.astype(str).str.strip().str.lower().map(mapping)
    if converted.isna().any():
        raise ValueError("Weekend must contain True/False or 1/0 values.")
    return converted.astype(int)


def prepare_features(data):
    """Validate and arrange applicant/session features in training order."""
    missing = [col for col in FEATURES if col not in data.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))

    prepared = data[FEATURES].copy()
    prepared["Weekend"] = normalize_boolean_column(prepared["Weekend"])

    for col in NUMERIC_FEATURES:
        prepared[col] = pd.to_numeric(prepared[col], errors="coerce")

    for col in CATEGORICAL_FEATURES:
        prepared[col] = prepared[col].astype("object")

    return prepared


@st.cache_resource(show_spinner="Training the purchase prediction model...")
def train_model(data_file_bytes):
    """Train and evaluate the model when the app starts; no .pkl file is used."""
    from io import BytesIO

    df = pd.read_csv(BytesIO(data_file_bytes))

    if TARGET not in df.columns:
        raise ValueError(f"The dataset must contain a '{TARGET}' target column.")

    df = df.dropna(subset=[TARGET]).copy()
    X = prepare_features(df)
    y = normalize_boolean_column(df[TARGET])

    numeric_pipeline = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    drop="first",
                    handle_unknown="ignore",
                    sparse_output=False
                )
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
        ],
        remainder="drop"
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", DecisionTreeClassifier(random_state=42))
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    parameter_grid = {
        "model__max_depth": [4, 6, 8],
        "model__min_samples_leaf": [20, 30, 50]
    }

    cv_strategy = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=parameter_grid,
        cv=cv_strategy,
        scoring="f1",
        n_jobs=-1
    )

    grid_search.fit(X_train, y_train)

    predictions = grid_search.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, predictions),
        "classification_report": classification_report(
            y_test,
            predictions,
            target_names=["No Purchase", "Purchase"],
            output_dict=True,
            zero_division=0
        ),
        "best_cv_f1": grid_search.best_score_,
        "best_params": grid_search.best_params_,
        "test_size": len(y_test),
        "total_rows": len(df),
        "purchase_rate": float(y.mean())
    }

    return grid_search.best_estimator_, metrics, df


# ---------------------------------------------------------
# Load dataset and train model
# ---------------------------------------------------------
try:
    with open(DATA_PATH, "rb") as file:
        dataset_bytes = file.read()

    model, metrics, training_df = train_model(dataset_bytes)

except FileNotFoundError:
    st.error(
        f"Dataset '{DATA_PATH}' was not found. Keep app.py and "
        f"{DATA_PATH} in the same folder."
    )
    st.stop()
except Exception as error:
    st.error(f"Could not load the dataset or train the model: {error}")
    st.stop()


# ---------------------------------------------------------
# Sidebar
# ---------------------------------------------------------
st.sidebar.header("Project Information")
st.sidebar.write("**Model:** Decision Tree Classifier")
st.sidebar.write("**Tuning:** GridSearchCV")
st.sidebar.write("**Scoring:** F1 Score")
st.sidebar.write("**Cross-validation:** 5-Fold Stratified CV")
st.sidebar.write("**Benchmark F1:** 0.55")
st.sidebar.caption(
    "The model is trained from the CSV dataset when the app starts. "
    "No pre-trained .pkl file is required."
)


# ---------------------------------------------------------
# Model performance
# ---------------------------------------------------------
st.header("Model Performance")

m1, m2, m3, m4 = st.columns(4)
m1.metric("Test F1 Score", f"{metrics['f1']:.4f}")
m2.metric("Precision", f"{metrics['precision']:.4f}")
m3.metric("Recall", f"{metrics['recall']:.4f}")
m4.metric("Accuracy", f"{metrics['accuracy']:.4f}")

if metrics["f1"] >= 0.55:
    st.success(
        f"Benchmark achieved: test F1 Score is {metrics['f1']:.4f}, "
        "which is at or above 0.55."
    )
else:
    st.warning(
        f"Benchmark not achieved: test F1 Score is {metrics['f1']:.4f}; "
        "the required benchmark is 0.55."
    )

with st.expander("View model details"):
    st.write("**Best parameters:**")
    st.json(metrics["best_params"])
    st.write(f"**Best cross-validation F1 Score:** {metrics['best_cv_f1']:.4f}")
    st.write(f"**Training dataset rows:** {metrics['total_rows']:,}")
    st.write(f"**Test samples:** {metrics['test_size']:,}")
    st.write(f"**Purchase rate:** {metrics['purchase_rate']:.2%}")


# ---------------------------------------------------------
# Confusion matrix and classification report
# ---------------------------------------------------------
left, right = st.columns(2)

with left:
    st.subheader("Confusion Matrix")
    cm = metrics["confusion_matrix"]
    fig, ax = plt.subplots(figsize=(5, 4))
    image = ax.imshow(cm, interpolation="nearest")
    ax.set_title("Decision Tree – Test Set")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticks([0, 1], labels=["No Purchase", "Purchase"])
    ax.set_yticks([0, 1], labels=["No Purchase", "Purchase"])

    for row in range(2):
        for col in range(2):
            ax.text(col, row, str(cm[row, col]), ha="center", va="center")

    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with right:
    st.subheader("Classification Report")
    report = metrics["classification_report"]
    report_df = pd.DataFrame(report).transpose()
    st.dataframe(report_df.round(3), use_container_width=True)


# ---------------------------------------------------------
# Individual session prediction
# ---------------------------------------------------------
st.divider()
st.header("Predict Purchase for a Website Visitor")
st.write(
    "Enter the visitor's browsing-session details. The model will estimate "
    "whether the visitor is likely to make a purchase."
)

with st.form("single_prediction_form"):
    st.subheader("Page Visit Information")
    c1, c2, c3 = st.columns(3)

    with c1:
        administrative = st.number_input("Administrative pages", min_value=0, value=2, step=1)
        administrative_duration = st.number_input("Administrative duration (seconds)", min_value=0.0, value=60.0)
        informational = st.number_input("Informational pages", min_value=0, value=1, step=1)
        informational_duration = st.number_input("Informational duration (seconds)", min_value=0.0, value=30.0)

    with c2:
        product_related = st.number_input("Product-related pages", min_value=0, value=20, step=1)
        product_duration = st.number_input("Product-related duration (seconds)", min_value=0.0, value=600.0)
        bounce_rates = st.number_input("Bounce rates", min_value=0.0, max_value=1.0, value=0.02, format="%.4f")
        exit_rates = st.number_input("Exit rates", min_value=0.0, max_value=1.0, value=0.04, format="%.4f")

    with c3:
        page_values = st.number_input("Page values", min_value=0.0, value=5.0)
        special_day = st.number_input("Special day (0 to 1)", min_value=0.0, max_value=1.0, value=0.0, step=0.1)
        month = st.selectbox("Month", sorted(training_df["Month"].dropna().astype(str).unique()))
        visitor_type = st.selectbox("Visitor type", sorted(training_df["VisitorType"].dropna().astype(str).unique()))

    st.subheader("Visitor and Technical Information")
    d1, d2, d3, d4 = st.columns(4)

    with d1:
        operating_systems = st.selectbox(
            "Operating system",
            sorted(training_df["OperatingSystems"].dropna().astype(int).unique().tolist())
        )
    with d2:
        browser = st.selectbox(
            "Browser",
            sorted(training_df["Browser"].dropna().astype(int).unique().tolist())
        )
    with d3:
        region = st.selectbox(
            "Region",
            sorted(training_df["Region"].dropna().astype(int).unique().tolist())
        )
    with d4:
        traffic_type = st.selectbox(
            "Traffic type",
            sorted(training_df["TrafficType"].dropna().astype(int).unique().tolist())
        )

    weekend = st.checkbox("Visit occurred on a weekend")

    submitted = st.form_submit_button("Predict Purchase", type="primary", use_container_width=True)

if submitted:
    input_data = pd.DataFrame([{
        "Administrative": administrative,
        "Administrative_Duration": administrative_duration,
        "Informational": informational,
        "Informational_Duration": informational_duration,
        "ProductRelated": product_related,
        "ProductRelated_Duration": product_duration,
        "BounceRates": bounce_rates,
        "ExitRates": exit_rates,
        "PageValues": page_values,
        "SpecialDay": special_day,
        "Month": month,
        "OperatingSystems": operating_systems,
        "Browser": browser,
        "Region": region,
        "TrafficType": traffic_type,
        "VisitorType": visitor_type,
        "Weekend": int(weekend)
    }])

    prediction = int(model.predict(input_data)[0])
    probability = float(model.predict_proba(input_data)[0][1])

    st.subheader("Prediction Result")
    result_col1, result_col2 = st.columns(2)

    with result_col1:
        if prediction == 1:
            st.success("Prediction: Purchase likely")
        else:
            st.info("Prediction: Purchase unlikely")

    with result_col2:
        st.metric("Estimated purchase probability", f"{probability:.1%}")

    st.progress(probability)


# ---------------------------------------------------------
# Batch prediction
# ---------------------------------------------------------
st.divider()
st.header("Batch Prediction")
st.write(
    "Upload a CSV containing the 17 input feature columns. "
    "The Revenue target column is not required."
)

with st.expander("Required CSV columns"):
    st.code(", ".join(FEATURES))

batch_file = st.file_uploader(
    "Upload visitor-session CSV",
    type=["csv"],
    key="batch_csv"
)

if batch_file is not None:
    try:
        batch_df = pd.read_csv(batch_file)
        batch_features = prepare_features(batch_df)

        batch_predictions = model.predict(batch_features)
        batch_probabilities = model.predict_proba(batch_features)[:, 1]

        results = batch_df.copy()
        results["Predicted_Revenue"] = np.where(
            batch_predictions == 1, "Purchase", "No Purchase"
        )
        results["Purchase_Probability"] = batch_probabilities.round(4)

        st.success(f"Generated predictions for {len(results):,} visitor sessions.")
        st.dataframe(results.head(100), use_container_width=True)

        csv_data = results.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download predictions as CSV",
            data=csv_data,
            file_name="shopsmart_predictions.csv",
            mime="text/csv"
        )

    except Exception as error:
        st.error(f"Could not process the uploaded CSV: {error}")


# ---------------------------------------------------------
# Dataset overview
# ---------------------------------------------------------
with st.expander("Explore training dataset"):
    st.write("Dataset preview")
    st.dataframe(training_df.head(10), use_container_width=True)

    st.write("Target distribution")
    target_counts = training_df[TARGET].value_counts().rename(
        index={False: "No Purchase", True: "Purchase"}
    )
    st.bar_chart(target_counts)

st.caption(
    "Disclaimer: This is an educational machine learning project. "
    "Predictions are estimates based on the supplied dataset and should "
    "not be treated as guarantees of customer behaviour."
)
