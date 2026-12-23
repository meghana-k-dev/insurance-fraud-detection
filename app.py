
"""Insurance Fraud Detection System - Streamlit web app.

Run locally:
    python -m streamlit run app.py
"""

import shutil

import pandas as pd
import streamlit as st

import config
from src import data_loader, history
from src.evaluate import MODEL_LABELS, build_markdown_report, metrics_table
from src.hybrid_ensemble import META_FEATURES
from src.predict import (
    ClaimValidationError,
    ModelNotTrainedError,
    load_artifacts,
    model_available,
    predict_claim,
)
from src import visualizations as viz


# ---------------------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------------------

st.set_page_config(
    page_title="Insurance Fraud Detection System",
    page_icon="🛡️",
    layout="wide",
)

PAGES = [
    "Dashboard",
    "Dataset Explorer",
    "Train and Evaluate Models",
    "Predict New Claim",
    "Prediction History",
    "About the Project",
]

DISCLAIMER = (
    "This result is a screening aid to help investigators prioritise claims. "
    "It is not proof of fraud; every flagged claim needs human review."
)


# ---------------------------------------------------------------------
# FINAL CANDIDATE MODEL PATHS
# ---------------------------------------------------------------------

FINAL_MODELS_DIR = config.MODELS_DIR / "final_candidate"
FINAL_REPORTS_DIR = config.REPORTS_DIR / "final_candidate"


# ---------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------

def show_chart(fig, key=None):
    """Display Plotly charts across Streamlit versions."""
    try:
        st.plotly_chart(fig, width="stretch", key=key)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, key=key)


def go_to(page: str):
    st.session_state["page"] = page


@st.cache_resource(show_spinner=False)
def _cached_artifacts(version: float):
    """Load the final candidate model."""
    return load_artifacts(models_dir=FINAL_MODELS_DIR)


def get_artifacts():
    """Load the saved final candidate model."""
    if not model_available(models_dir=FINAL_MODELS_DIR):
        return None

    try:
        model_path = FINAL_MODELS_DIR / config.MODEL_FILENAME
        return _cached_artifacts(model_path.stat().st_mtime)

    except ModelNotTrainedError as exc:
        st.error(str(exc))
        return None


def no_model_notice():
    st.warning("Final candidate model not found.")

    st.button(
        "Go to Train and Evaluate Models",
        on_click=go_to,
        args=("Train and Evaluate Models",),
    )


def synthetic_banner(meta):
    if meta and meta.get("synthetic_data"):
        st.error(
            "The current model was trained on SYNTHETIC DEMO DATA. "
            "Its scores do not reflect real fraud-detection performance."
        )


def load_preds():
    path = FINAL_REPORTS_DIR / config.TEST_PREDICTIONS_FILENAME
    return pd.read_csv(path) if path.exists() else None


def load_importance():
    path = FINAL_REPORTS_DIR / config.FEATURE_IMPORTANCE_FILENAME
    return pd.read_csv(path) if path.exists() else None


def format_metric_table(table: pd.DataFrame):
    numeric = [c for c in table.columns if c != "Model"]
    return table.style.format({c: "{:.3f}" for c in numeric})


# ---------------------------------------------------------------------
# DASHBOARD
# ---------------------------------------------------------------------

def page_dashboard():

    st.markdown(
        """
        <div style="
            padding: 28px;
            border-radius: 14px;
            background: linear-gradient(120deg, #10243A, #245B78);
            color: white;
            margin-bottom: 24px;
        ">
            <h1 style="color:white; margin-bottom:8px;">
                🛡️ Insurance Fraud Detection
            </h1>
            <p style="font-size:16px; color:#E2EDF5; margin-bottom:0;">
                
                      A Hybrid AI/ML Framework for Insurance Fraud Detection

            
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write(
        "An intelligent screening system that combines multiple "
        "machine-learning algorithms to identify potentially "
        "fraudulent automobile insurance claims."
    )

    artifacts = get_artifacts()
    meta = artifacts["metadata"] if artifacts else None

    synthetic_banner(meta)

    st.subheader("📊 Dataset Overview")

    if meta:

        dist = meta["class_distribution"]
        total = sum(dist.values())
        fraud = dist.get("Fraud", 0)
        genuine = dist.get("Genuine", 0)

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Total Claims", f"{total:,}")
        c2.metric("Genuine Claims", f"{genuine:,}")
        c3.metric("Fraudulent Claims", f"{fraud:,}")
        c4.metric(
            "Fraud Percentage",
            f"{fraud / total:.2%}" if total else "—",
        )

        st.caption(
            f"Training date: {meta['created_at']} | "
            f"Dataset: {meta['data_source']}"
        )

        st.divider()

        st.subheader("🎯 Model Performance Overview")

        h = meta["metrics"]["hybrid"]

        st.caption(
            "Final hybrid model performance on the held-out test dataset."
        )

        m1, m2, m3 = st.columns(3)
        m4, m5, m6 = st.columns(3)

        m1.metric("Accuracy", f"{h['accuracy']:.2%}")
        m2.metric("Precision", f"{h['precision']:.2%}")
        m3.metric("Recall", f"{h['recall']:.2%}")

        m4.metric("F1-Score", f"{h['f1']:.2%}")
        m5.metric("ROC-AUC", f"{h['roc_auc']:.2%}")
        m6.metric("PR-AUC", f"{h['pr_auc']:.2%}")

        st.caption(
            f"Test samples: {meta['n_test']:,} | "
            f"Decision threshold: {meta['threshold']:.2f}"
        )

        st.divider()

        st.subheader("📈 Claims Distribution")

        left, right = st.columns(2)

        with left:
            show_chart(
                viz.class_distribution_fig(dist),
                key="dash_dist",
            )

        with right:
            st.markdown("#### Understanding the dataset")

            st.write(
                "The dataset contains both genuine and fraudulent "
                "insurance claims. Fraudulent claims represent a "
                "small proportion of the total records."
            )

            st.info(
                "Class imbalance is an important challenge in fraud "
                "detection. Precision, Recall, F1-score and PR-AUC "
                "are therefore important evaluation measures."
            )

            st.markdown("**Model architecture**")

            st.write(
                "Random Forest + Decision Tree + Isolation Forest "
                "+ K-Means → Logistic Regression meta-learner"
            )

        st.divider()

        st.subheader("🧠 About the Hybrid Model")

        a, b = st.columns(2)

        with a:
            st.markdown("**Base learning algorithms**")
            st.write("- Random Forest")
            st.write("- Decision Tree")
            st.write("- Isolation Forest")
            st.write("- K-Means Clustering")

        with b:
            st.markdown("**Final prediction layer**")
            st.write(
                "A Logistic Regression meta-learner combines "
                "the four model scores to produce the final "
                "fraud probability."
            )

        st.divider()

        st.subheader("🔍 Analyze a New Insurance Claim")

        st.write(
            "Enter the policy, customer, vehicle and incident "
            "details to estimate the likelihood that a claim "
            "may require further investigation."
        )

        st.button(
            "➡️ Predict a New Claim",
            type="primary",
            on_click=go_to,
            args=("Predict New Claim",),
        )

    else:

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Total Claims", "—")
        c2.metric("Genuine Claims", "—")
        c3.metric("Fraudulent Claims", "—")
        c4.metric("Model Status", "Not trained")

        st.info("The final candidate model could not be loaded.")

        no_model_notice()

    st.divider()

    st.warning(
        "⚠️ This system is a decision-support and screening tool. "
        "A high fraud probability does not prove fraud. "
        "Every flagged claim requires human investigation and review."
    )


# ---------------------------------------------------------------------
# DATASET EXPLORER
# ---------------------------------------------------------------------

def page_explorer():

    st.title("📂 Dataset Explorer")

    uploaded = st.file_uploader(
        "Upload a claims CSV to explore",
        type=["csv"],
    )

    df, label = None, None

    if uploaded is not None:

        try:
            df = data_loader.normalize_columns(
                pd.read_csv(
                    uploaded,
                    keep_default_na=False,
                    na_values=[""],
                )
            )

            label = f"Uploaded: {uploaded.name}"

        except Exception as exc:
            st.error(f"Could not read the file as a CSV: {exc}")
            return

    elif config.DEFAULT_DATA_PATH.exists():

        df = data_loader.load_raw_csv(config.DEFAULT_DATA_PATH)
        label = f"Production dataset: {config.DEFAULT_DATA_PATH.name}"

    else:

        st.info(
            "No dataset is available on the server. "
            "Upload a CSV above to explore it."
        )
        return

    st.subheader(label)

    s = data_loader.summarize_dataframe(df)

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Rows", f"{s['rows']:,}")
    c2.metric("Columns", s["columns"])
    c3.metric("Duplicate rows", s["duplicate_rows"])
    c4.metric(
        "Columns with missing values",
        len(s["missing_values"]),
    )

    if not s["has_target"]:
        st.error(
            f"Column `{config.TARGET_COL}` was not found."
        )

    if s["missing_required_columns"]:
        st.warning(
            "Columns required by the model are missing: "
            f"{s['missing_required_columns']}"
        )

    st.write("**Preview**")
    st.dataframe(df.head(50))

    left, right = st.columns(2)

    with left:

        st.write("**Missing-value summary**")

        miss = pd.DataFrame(
            {
                "missing (blank)": df.isna().sum(),
                "placeholder values": [
                    s["placeholder_values"].get(c, 0)
                    for c in df.columns
                ],
            }
        )

        miss = miss[(miss > 0).any(axis=1)]

        st.dataframe(
            miss if len(miss)
            else pd.DataFrame({"result": ["No missing values"]})
        )

        st.caption(
            "Placeholders represent unknown values in the dataset. "
            "The preprocessing pipeline handles these values."
        )

    with right:

        if s["class_distribution"]:

            show_chart(
                viz.class_distribution_fig(s["class_distribution"]),
                key="explorer_dist",
            )

        else:
            st.info("Class distribution is unavailable.")

    st.write("**Descriptive statistics (numeric columns)**")
    st.dataframe(df.describe().T)

    if uploaded is not None:

        st.divider()

        st.info(
            "Uploaded files can be explored here. "
            "Dataset replacement and model retraining are not enabled "
            "in this deployed application."
        )


# ---------------------------------------------------------------------
# EVALUATION RESULTS
# ---------------------------------------------------------------------

def render_evaluation(meta: dict, key_prefix: str):

    metrics = meta["metrics"]

    synthetic_banner(meta)

    table = metrics_table(metrics)

    st.subheader("Individual model comparison (test set)")

    st.dataframe(format_metric_table(table))

    st.caption(
        "Isolation Forest and K-Means are unsupervised models. "
        "An unusual claim is not necessarily fraudulent."
    )

    show_chart(
        viz.comparison_fig(table),
        key=f"{key_prefix}_cmp",
    )

    preds = load_preds()

    left, right = st.columns(2)

    with left:

        show_chart(
            viz.confusion_matrix_fig(
                metrics["hybrid"]["confusion_matrix"]
            ),
            key=f"{key_prefix}_cm",
        )

    with right:

        if preds is not None:

            show_chart(
                viz.roc_fig(preds),
                key=f"{key_prefix}_roc",
            )

    imp = load_importance()

    if imp is not None:

        show_chart(
            viz.feature_importance_fig(imp),
            key=f"{key_prefix}_imp",
        )

    with st.expander(
        "Hybrid classification report and meta-learner weights"
    ):

        st.code(metrics["hybrid"]["classification_report"])

        coefs = meta["meta_learner_coefficients"]

        st.write(
            "Logistic Regression coefficients:"
        )

        st.dataframe(pd.DataFrame({"weight": coefs}))

        st.write(
            "Cross-validated ROC-AUC on training data:"
        )

        st.dataframe(
            pd.DataFrame({"ROC-AUC": meta["cv_roc_auc"]})
            .rename(index=MODEL_LABELS)
        )

    d1, d2 = st.columns(2)

    d1.download_button(
        "⬇️ Download evaluation report (Markdown)",
        build_markdown_report(meta),
        file_name="evaluation_report.md",
        key=f"{key_prefix}_dl_md",
    )

    d2.download_button(
        "⬇️ Download metrics table (CSV)",
        table.to_csv(index=False),
        file_name="model_metrics.csv",
        key=f"{key_prefix}_dl_csv",
    )


# ---------------------------------------------------------------------
# TRAIN AND EVALUATE PAGE
# ---------------------------------------------------------------------

def page_train():

    st.title("⚙️ Train and Evaluate Models")

    artifacts = get_artifacts()

    if not artifacts:

        no_model_notice()
        return

    meta = artifacts["metadata"]

    st.success(
        "Final candidate model is available. "
        f"Training date: {meta['created_at']}"
    )

    st.info(
        "This deployed website uses the saved final candidate model. "
        "The original dataset and training environment are not included "
        "in the public deployment. Retraining is therefore disabled here."
    )

    st.subheader("Final Model Evaluation")

    render_evaluation(meta, "train")


# ---------------------------------------------------------------------
# PREDICTION FORM
# ---------------------------------------------------------------------

FIELD_LABELS = {
    "age": "Age of policy holder",
    "sex": "Sex",
    "marital_status": "Marital status",
    "age_of_policy_holder": "Age band of policy holder",
    "policy_type": "Policy type",
    "base_policy": "Base policy",
    "deductible": "Deductible",
    "driver_rating": "Driver rating (1-4)",
    "agent_type": "Agent type",
    "past_number_of_claims": "Past number of claims",
    "address_change_claim": "Address change before claim",
    "number_of_cars": "Number of cars on policy",
    "month": "Accident month",
    "week_of_month": "Accident week of month (1-5)",
    "day_of_week": "Accident day of week",
    "accident_area": "Accident area",
    "fault": "Fault",
    "police_report_filed": "Police report filed",
    "witness_present": "Witness present",
    "days_policy_accident": "Days from policy start to accident",
    "make": "Vehicle make",
    "vehicle_category": "Vehicle category",
    "vehicle_price": "Vehicle price",
    "age_of_vehicle": "Age of vehicle",
    "month_claimed": "Month claim was filed",
    "week_of_month_claimed": "Claim week of month (1-5)",
    "day_of_week_claimed": "Claim day of week",
    "days_policy_claim": "Days from policy start to claim",
    "number_of_supplements": "Number of supplements",
}

FORM_SECTIONS = {

    "Policy and Customer Details": [
        "age",
        "age_of_policy_holder",
        "sex",
        "marital_status",
        "policy_type",
        "base_policy",
        "deductible",
        "driver_rating",
        "agent_type",
        "past_number_of_claims",
        "address_change_claim",
        "number_of_cars",
    ],

    "Incident (Accident) Details": [
        "month",
        "week_of_month",
        "day_of_week",
        "accident_area",
        "fault",
        "police_report_filed",
        "witness_present",
        "days_policy_accident",
    ],

    "Vehicle and Claim Details": [
        "make",
        "vehicle_category",
        "vehicle_price",
        "age_of_vehicle",
        "month_claimed",
        "week_of_month_claimed",
        "day_of_week_claimed",
        "days_policy_claim",
        "number_of_supplements",
    ],
}


def _ordered(col: str, options: list) -> list:

    order = config.CATEGORY_ORDER.get(col)

    if not order:
        return options

    rank = {
        v.lower(): i
        for i, v in enumerate(order)
    }

    return sorted(
        options,
        key=lambda v: rank.get(str(v).lower(), 999),
    )


def _number_input(col: str, schema: dict, key: str):

    lo, hi = config.VALIDATION_RULES[col]

    default = min(
        max(schema["numeric"][col]["median"], lo),
        hi,
    )

    if col in config.INTEGER_FIELDS:

        return st.number_input(
            FIELD_LABELS[col],
            int(lo),
            int(hi),
            int(round(default)),
            step=1,
            key=key,
        )

    return st.number_input(
        FIELD_LABELS[col],
        float(lo),
        float(hi),
        float(default),
        step=50.0,
        key=key,
    )


# ---------------------------------------------------------------------
# PREDICT NEW CLAIM
# ---------------------------------------------------------------------

def page_predict():

    st.title("🔍 Predict New Insurance Claim")

    artifacts = get_artifacts()

    if not artifacts:
        no_model_notice()
        return

    schema = artifacts["schema"]
    meta = artifacts["metadata"]

    synthetic_banner(meta)

    st.caption(
        "Enter the claim details. The saved preprocessing pipeline "
        "creates the required derived features automatically."
    )

    with st.form("claim_form"):

        claim = {}

        for section, fields in FORM_SECTIONS.items():

            st.subheader(section)

            cols = st.columns(3)

            for i, col in enumerate(fields):

                with cols[i % 3]:

                    if col in schema["categorical"]:

                        claim[col] = st.selectbox(
                            FIELD_LABELS[col],
                            _ordered(
                                col,
                                schema["categorical"][col],
                            ),
                            key=f"f_{col}",
                        )

                    else:

                        claim[col] = _number_input(
                            col,
                            schema,
                            f"f_{col}",
                        )

        save_hist = st.checkbox(
            "Save a short summary to local demo history",
            value=True,
        )

        submitted = st.form_submit_button(
            "Predict Claim",
            type="primary",
        )

    if submitted:

        try:

            result = predict_claim(claim, artifacts)

        except ClaimValidationError as exc:

            st.session_state.pop("last_result", None)

            st.error("Please correct the following:")

            for e in exc.errors:
                st.write(f"- {e}")

        except Exception as exc:

            st.session_state.pop("last_result", None)

            st.error(f"Prediction failed: {exc}")

        else:

            st.session_state["last_result"] = result

            if save_hist:
                history.add_record(claim, result)

    result = st.session_state.get("last_result")

    if result:

        st.divider()

        p = result["fraud_probability"]
        t = result["threshold"]

        left, right = st.columns(2)

        with left:

            show_chart(
                viz.gauge_fig(p, t),
                key="gauge",
            )

            st.progress(
                p,
                text=f"Fraud probability: {p:.1%} "
                     f"(decision threshold {t:.0%})",
            )

        with right:

            st.metric(
                "Fraud probability",
                f"{p:.1%}",
            )

            if result["predicted_class"] == 1:

                st.error(
                    f"### {result['label']}\n"
                    "The score is at or above the threshold. "
                    "Consider referring this claim for investigation."
                )

            else:

                st.success(
                    f"### {result['label']}\n"
                    "The score is below the threshold."
                )

            for warning in result["warnings"]:
                st.warning(warning)

        st.subheader("Individual Model Scores")

        explain = {

            "rf_probability":
                "Random Forest: fraud probability learned from labelled claims.",

            "dt_probability":
                "Decision Tree: fraud probability from a decision tree.",

            "isolation_forest_score":
                "Isolation Forest: how unusual the claim is compared "
                "with training claims. Unusual does not mean fraudulent.",

            "kmeans_cluster_risk":
                "K-Means: historical fraud rate among similar training claims.",
        }

        rows = [
            {
                "Model": MODEL_LABELS[k],
                "Score": round(result["scores"][k], 3),
                "Meaning": explain[k],
            }
            for k in META_FEATURES
        ]

        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
        )

        st.caption(
            "The Logistic Regression meta-learner combines these "
            "four scores into the final probability."
        )

        st.warning(DISCLAIMER)


# ---------------------------------------------------------------------
# PREDICTION HISTORY
# ---------------------------------------------------------------------

def page_history():

    st.title("🕒 Prediction History")

    st.info(
        "Demonstration only: prediction history is stored as a local CSV. "
        "It is not a secure production audit log."
    )

    df = history.load_history()

    if df.empty:

        st.write("No predictions saved yet.")
        return

    st.dataframe(
        df.iloc[::-1],
        hide_index=True,
    )

    confirm = st.checkbox(
        "Confirm: delete all local history"
    )

    if st.button(
        "Clear history",
        disabled=not confirm,
    ):

        history.clear_history()
        st.rerun()


# ---------------------------------------------------------------------
# ABOUT THE PROJECT
# ---------------------------------------------------------------------

def page_about():

    st.title("ℹ️ About the Project")

    st.markdown(
        """
**Project Title:** 
                      A Hybrid AI/ML Framework for Insurance Fraud Detection


**Objective:** Build a screening tool that estimates whether an
automobile insurance claim is potentially fraudulent or likely genuine.
It does not prove fraud.

**Dataset:** `fraud_oracle.csv`, containing 15,420 automobile insurance
claims from 1994-1996. The target column is `FraudFound_P`.

**Methodology:**

1. Data cleaning and preprocessing.
2. Feature engineering.
3. Stratified training and test split.
4. Cross-validation and out-of-fold predictions.
5. Training four base learning algorithms.
6. Logistic Regression meta-learning.
7. Final evaluation on the held-out test dataset.

**Algorithms:**

- Random Forest
- Decision Tree
- Isolation Forest
- K-Means Clustering
- Logistic Regression meta-learner

**Evaluation Metrics:**

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- PR-AUC

**Known Limitations:**

- Fraudulent claims form a small proportion of the dataset.
- The data covers 1994-1996 and a single insurer.
- Results may not generalise to other insurers or current claims.
- Predictions can be wrong and can reflect biases in the data.

**Important:** Always use human investigation and review before
making decisions about insurance claims.
        """
    )


# ---------------------------------------------------------------------
# MAIN APPLICATION
# ---------------------------------------------------------------------

def main():

    st.session_state.setdefault(
        "page",
        PAGES[0],
    )

    st.sidebar.title("🛡️ Insurance Fraud Detection")

    st.sidebar.radio(
        "Navigation",
        PAGES,
        key="page",
    )

    st.sidebar.caption(
        "Screening aid only - not proof of fraud."
    )

    pages = {

        "Dashboard": page_dashboard,

        "Dataset Explorer": page_explorer,

        "Train and Evaluate Models": page_train,

        "Predict New Claim": page_predict,

        "Prediction History": page_history,

        "About the Project": page_about,
    }

    pages[st.session_state["page"]]()


main()
