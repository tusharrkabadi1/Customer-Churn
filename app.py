import json
import os
from datetime import datetime

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


# =========================================================
# PAGE CONFIGURATION
# =========================================================
st.set_page_config(
    page_title="Customer Intelligence | Churn AI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# PROJECT CONFIGURATION
# =========================================================
MODEL_FILES = {
    "Logistic Regression": "models/logistic_regression.pkl",
    "Random Forest": "models/random_forest.pkl",
    "Gradient Boosting": "models/gradient_boosting.pkl",
    "XGBoost": "models/xgboost.pkl",
}

THRESHOLDS_FILE = "models/decision_thresholds.json"
COMPARISON_FILE = "reports/model_comparison.csv"
TEST_METRICS_FILE = "reports/test_metrics.csv"
CONFUSION_FILE = "reports/confusion_matrices.json"
BEST_MODEL_FILE = "models/best_model_name.txt"

# IBM Telco Customer Churn dataset summary
TOTAL_CUSTOMERS = 7043
RETAINED_CUSTOMERS = 5174
CHURNED_CUSTOMERS = 1869
CHURN_RATE = CHURNED_CUSTOMERS / TOTAL_CUSTOMERS


# =========================================================
# GLOBAL STYLING
# =========================================================
st.markdown(
    """
    <style>
    :root {
        --page: #0B1218;
        --panel: #121F28;
        --panel-soft: #172832;
        --border: #263E49;
        --teal: #35C6B0;
        --teal-dark: #168C83;
        --text: #F2F6F8;
        --muted: #9CB0BA;
    }

    .stApp {
        background:
            radial-gradient(circle at 15% 0%, rgba(28, 113, 137, 0.15), transparent 30%),
            linear-gradient(145deg, #0B1218 0%, #101C24 55%, #0B1218 100%);
        color: var(--text);
    }

    [data-testid="stHeader"] {
        background: rgba(11, 18, 24, 0.75);
    }

    [data-testid="stSidebar"] {
        background: #0D1820;
        border-right: 1px solid var(--border);
    }

    [data-testid="stMetric"] {
        background: linear-gradient(145deg, #172832, #12212A);
        border: 1px solid #294653;
        border-radius: 14px;
        padding: 17px 18px;
        min-height: 112px;
    }

    [data-testid="stMetricLabel"] {
        color: #AABCC5;
    }

    [data-testid="stMetricValue"] {
        color: #F4F8FA;
        font-weight: 700;
    }

    h1, h2, h3 {
        color: #F4F8FA;
        letter-spacing: -0.35px;
    }

    h2 {
        padding-top: 4px;
    }

    p, label, li {
        color: #D2DDE2;
    }

    .hero {
        padding: 26px 28px 24px 28px;
        border: 1px solid #294653;
        border-radius: 18px;
        background: linear-gradient(115deg, rgba(24, 55, 68, 0.96), rgba(15, 31, 40, 0.96));
        margin-bottom: 18px;
    }

    .hero-kicker {
        color: #65D7C5;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 2.4px;
        margin-bottom: 10px;
    }

    .hero-title {
        color: #FFFFFF;
        font-size: clamp(28px, 3.2vw, 42px);
        font-weight: 750;
        line-height: 1.12;
        margin: 0;
    }

    .hero-subtitle {
        color: #B7C7CE;
        font-size: 16px;
        margin-top: 10px;
        margin-bottom: 0;
    }

    .section-note {
        color: #91A8B3;
        font-size: 13px;
        margin-top: -8px;
    }

    .panel {
        background: #13232C;
        border: 1px solid #294653;
        border-radius: 14px;
        padding: 18px 20px;
    }

    .status-pill {
        display: inline-block;
        border: 1px solid #2E776F;
        background: rgba(53, 198, 176, 0.10);
        color: #70E0CF;
        border-radius: 30px;
        padding: 5px 11px;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 1px;
    }

    .stButton > button, .stDownloadButton > button {
        background: linear-gradient(90deg, #168C83, #20A99C);
        color: white;
        border: 0;
        border-radius: 9px;
        font-weight: 650;
        min-height: 42px;
    }

    .stButton > button:hover, .stDownloadButton > button:hover {
        background: #27B8A8;
        color: white;
        border: 0;
    }

    div[data-baseweb="tab-list"] {
        gap: 8px;
        border-bottom: 1px solid #294653;
    }

    button[data-baseweb="tab"] {
        color: #AABCC5;
        border-radius: 9px 9px 0 0;
        padding: 12px 16px;
    }

    button[data-baseweb="tab"][aria-selected="true"] {
        color: #66DCCB;
        border-bottom-color: #35C6B0;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid #294653;
        border-radius: 10px;
        overflow: hidden;
    }

    [data-testid="stProgressBar"] > div > div {
        background: linear-gradient(90deg, #168C83, #35C6B0);
    }

    .small-muted {
        color: #91A8B3;
        font-size: 12px;
    }

    hr {
        border-color: #263E49;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# HELPERS
# =========================================================
@st.cache_resource
def load_model(model_path: str):
    return joblib.load(model_path)


@st.cache_data
def load_csv(path: str):
    return pd.read_csv(path)


@st.cache_data
def load_json(path: str):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def show_metric_chart(metric_row: pd.Series, model_name: str):
    metric_names = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC",
        "PR-AUC",
    ]
    values = [float(metric_row[name]) * 100 for name in metric_names]

    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    fig.patch.set_facecolor("#13232C")
    ax.set_facecolor("#13232C")
    bars = ax.barh(metric_names, values, color="#35C6B0", height=0.58)
    ax.set_xlim(0, 105)
    ax.set_xlabel("Score (%)", color="#B7C7CE")
    ax.set_title(f"{model_name} — test performance", color="white", pad=14)
    ax.tick_params(colors="#C7D4D9")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#42606B")
    ax.grid(axis="x", alpha=0.15, color="white")
    ax.set_axisbelow(True)

    for bar, value in zip(bars, values):
        ax.text(
            min(value + 1.2, 99),
            bar.get_y() + bar.get_height() / 2,
            f"{value:.1f}%",
            va="center",
            color="white",
            fontsize=9,
        )

    fig.tight_layout()
    return fig


def show_confusion_matrix(matrix, model_name: str):
    matrix = np.asarray(matrix)
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    fig.patch.set_facecolor("#13232C")
    ax.set_facecolor("#13232C")
    image = ax.imshow(matrix, cmap="GnBu")

    ax.set_xticks([0, 1], labels=["Predicted stay", "Predicted churn"])
    ax.set_yticks([0, 1], labels=["Actual stay", "Actual churn"])
    ax.set_title(f"{model_name} — confusion matrix", color="white", pad=14)
    ax.tick_params(colors="#D2DDE2", labelsize=9)

    for row in range(2):
        for col in range(2):
            ax.text(
                col,
                row,
                f"{matrix[row, col]:,}",
                ha="center",
                va="center",
                color="#071218",
                fontsize=14,
                fontweight="bold",
            )

    for spine in ax.spines.values():
        spine.set_color("#42606B")

    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def risk_band(probability: float):
    if probability < 0.30:
        return "Low", "low"
    if probability < 0.60:
        return "Medium", "medium"
    return "High", "high"


def format_metrics(dataframe: pd.DataFrame):
    formatted = dataframe.copy()
    percentage_columns = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC",
        "PR-AUC",
    ]
    for column in percentage_columns:
        if column in formatted.columns:
            formatted[column] = formatted[column].map(
                lambda value: f"{float(value):.2%}"
            )
    if "Threshold" in formatted.columns:
        formatted["Threshold"] = formatted["Threshold"].map(
            lambda value: f"{float(value):.2%}"
        )
    return formatted


# =========================================================
# VALIDATE REQUIRED FILES
# =========================================================
required_files = [
    THRESHOLDS_FILE,
    COMPARISON_FILE,
    TEST_METRICS_FILE,
    CONFUSION_FILE,
    BEST_MODEL_FILE,
    *MODEL_FILES.values(),
]

missing_files = [path for path in required_files if not os.path.exists(path)]

if missing_files:
    st.markdown(
        """
        <div class="hero">
            <div class="hero-kicker">CUSTOMER INTELLIGENCE PLATFORM</div>
            <div class="hero-title">Dashboard setup required</div>
            <p class="hero-subtitle">Some model or evaluation files are missing.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.error("The following required files could not be found:")
    for path in missing_files:
        st.write(f"- `{path}`")
    st.info(
        "From your project root, run `python -m src.train` followed by "
        "`python -m src.evaluation`, then restart Streamlit."
    )
    st.stop()


# Load reports and configuration
decision_thresholds = load_json(THRESHOLDS_FILE)
validation_results = load_csv(COMPARISON_FILE)
test_results = load_csv(TEST_METRICS_FILE)
confusion_matrices = load_json(CONFUSION_FILE)

with open(BEST_MODEL_FILE, "r", encoding="utf-8") as file:
    best_model_name = file.read().strip()

if "history" not in st.session_state:
    st.session_state.history = []


# =========================================================
# SIDEBAR
# =========================================================
with st.sidebar:
    st.markdown("## ◈ Customer AI")
    st.caption("CUSTOMER INTELLIGENCE PLATFORM")
    st.divider()

    st.markdown("**PROJECT STATUS**")
    st.markdown(
        '<span class="status-pill">● MODELS LOADED</span>',
        unsafe_allow_html=True,
    )
    st.write("")
    st.markdown("**Model selected as best**")
    st.success(best_model_name)

    st.divider()
    st.markdown("**DATASET**")
    st.write("IBM Telco Customer Churn")
    st.caption("7,043 customer records")
    st.divider()
    st.caption("Machine Learning • Predictive Analytics • Retention")


# =========================================================
# HEADER
# =========================================================
st.markdown(
    """
    <div class="hero">
        <div class="hero-kicker">MACHINE LEARNING  /  CUSTOMER RETENTION</div>
        <div class="hero-title">Customer Intelligence Dashboard</div>
        <p class="hero-subtitle">
            AI-powered customer churn prediction and risk analytics
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# =========================================================
# NAVIGATION
# =========================================================
overview_tab, predict_tab, history_tab, about_tab = st.tabs(
    [
        "📊  Overview",
        "🔍  Predict Customer",
        "📁  Prediction History",
        "ℹ️  About Model",
    ]
)


# =========================================================
# OVERVIEW
# =========================================================
with overview_tab:
    st.header("Business Overview")
    st.markdown(
        '<p class="section-note">A snapshot of customer retention and model performance.</p>',
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Customers", f"{TOTAL_CUSTOMERS:,}")
    k2.metric("Retained Customers", f"{RETAINED_CUSTOMERS:,}")
    k3.metric("Churned Customers", f"{CHURNED_CUSTOMERS:,}")
    k4.metric("Overall Churn Rate", f"{CHURN_RATE:.2%}")

    st.divider()
    st.header("Model Performance")

    model_names = list(MODEL_FILES.keys())
    default_model_index = (
        model_names.index("Gradient Boosting")
        if "Gradient Boosting" in model_names
        else 0
    )

    selected_overview_model = st.selectbox(
        "Select a model to inspect",
        model_names,
        index=default_model_index,
        key="overview_model",
    )

    selected_rows = test_results[
        test_results["Model"] == selected_overview_model
    ]
    if selected_rows.empty:
        st.warning(
            f"No test metrics were found for {selected_overview_model}. "
            "Run the evaluation script again."
        )
    else:
        selected_metrics = selected_rows.iloc[0]
        st.caption(
            f"All metrics below are calculated on the held-out test set "
            f"for **{selected_overview_model}**."
        )

        m1, m2, m3 = st.columns(3)
        m1.metric("Accuracy", f"{selected_metrics['Accuracy']:.2%}")
        m2.metric("Precision", f"{selected_metrics['Precision']:.2%}")
        m3.metric("Recall", f"{selected_metrics['Recall']:.2%}")

        m4, m5, m6 = st.columns(3)
        m4.metric("F1 Score", f"{selected_metrics['F1 Score']:.2%}")
        m5.metric("ROC-AUC", f"{selected_metrics['ROC-AUC']:.2%}")
        m6.metric("PR-AUC", f"{selected_metrics['PR-AUC']:.2%}")

        left, right = st.columns([1, 1.25])
        with left:
            st.subheader("Confusion Matrix")
            if selected_overview_model in confusion_matrices:
                fig = show_confusion_matrix(
                    confusion_matrices[selected_overview_model],
                    selected_overview_model,
                )
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)
            else:
                st.info("Confusion matrix not found for this model.")

        with right:
            st.subheader("Performance Profile")
            fig = show_metric_chart(selected_metrics, selected_overview_model)
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

    st.divider()
    st.header("Compare All Models")
    st.markdown(
        '<p class="section-note">Validation-set results using a default classification threshold of 0.50.</p>',
        unsafe_allow_html=True,
    )

    st.dataframe(
        format_metrics(validation_results),
        use_container_width=True,
        hide_index=True,
    )

    if {"Model", "PR-AUC"}.issubset(validation_results.columns):
        st.subheader("Validation PR-AUC")
        chart_data = validation_results.set_index("Model")[["PR-AUC"]] * 100
        st.bar_chart(chart_data, y="PR-AUC", use_container_width=True)

    st.divider()
    st.header("Customer Churn Distribution")
    dist_left, dist_right = st.columns([1, 1.2])

    with dist_left:
        st.metric("Retained", f"{RETAINED_CUSTOMERS:,}", f"{1 - CHURN_RATE:.2%} of customers")
        st.metric("Churned", f"{CHURNED_CUSTOMERS:,}", f"{CHURN_RATE:.2%} of customers")

    with dist_right:
        fig, ax = plt.subplots(figsize=(6, 3.6))
        fig.patch.set_facecolor("#13232C")
        ax.set_facecolor("#13232C")
        ax.pie(
            [RETAINED_CUSTOMERS, CHURNED_CUSTOMERS],
            labels=["Retained", "Churned"],
            autopct="%1.1f%%",
            startangle=90,
            wedgeprops={"width": 0.42, "edgecolor": "#13232C"},
            textprops={"color": "#EAF1F4", "fontsize": 10},
        )
        ax.set_title("Customer distribution", color="white", pad=10)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)


# =========================================================
# PREDICT CUSTOMER
# =========================================================
with predict_tab:
    st.header("Customer Churn Prediction")
    st.markdown(
        '<p class="section-note">Enter a customer profile to estimate churn probability using one of the trained models.</p>',
        unsafe_allow_html=True,
    )

    with st.form("customer_prediction_form"):
        st.subheader("Model Configuration")
        selected_model_name = st.selectbox(
            "Prediction algorithm",
            list(MODEL_FILES.keys()),
            index=(
                list(MODEL_FILES.keys()).index("Gradient Boosting")
                if "Gradient Boosting" in MODEL_FILES
                else 0
            ),
        )
        st.caption(
            "The selected model and its validation-optimized decision threshold "
            "will be used for this prediction."
        )

        st.divider()
        st.subheader("Personal Information")
        col1, col2 = st.columns(2)

        with col1:
            gender = st.selectbox("Gender", ["Male", "Female"])
            senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
            partner = st.selectbox("Has Partner?", ["Yes", "No"])
            dependents = st.selectbox("Has Dependents?", ["Yes", "No"])

        with col2:
            tenure = st.number_input("Tenure (months)", min_value=0, max_value=72, value=12, step=1)
            phone = st.selectbox("Phone Service", ["Yes", "No"])
            multiple = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])

        st.divider()
        st.subheader("Service Information")
        col1, col2 = st.columns(2)

        with col1:
            internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
            security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
            backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
            device = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
            support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])

        with col2:
            tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
            movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
            payment = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )

        st.divider()
        st.subheader("Billing Information")
        col1, col2 = st.columns(2)

        with col1:
            monthly = st.number_input(
                "Monthly Charges ($)", min_value=0.0, value=70.0, step=1.0
            )
        with col2:
            total = st.number_input(
                "Total Charges ($)", min_value=0.0, value=840.0, step=10.0
            )

        submitted = st.form_submit_button(
            "Run Churn Prediction",
            type="primary",
            use_container_width=True,
        )

    if submitted:
        customer = {
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple,
            "InternetService": internet,
            "OnlineSecurity": security,
            "OnlineBackup": backup,
            "DeviceProtection": device,
            "TechSupport": support,
            "StreamingTV": tv,
            "StreamingMovies": movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total,
        }

        customer_df = pd.DataFrame([customer])

        try:
            model = load_model(MODEL_FILES[selected_model_name])
            threshold = float(decision_thresholds[selected_model_name])
            probability = float(model.predict_proba(customer_df)[0][1])
            prediction = int(probability >= threshold)
            risk, risk_key = risk_band(probability)
            result = "Likely to Churn" if prediction == 1 else "Likely to Stay"

            st.session_state.history.insert(
                0,
                {
                    "Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Model Used": selected_model_name,
                    "Churn Probability (%)": round(probability * 100, 2),
                    "Decision Threshold (%)": round(threshold * 100, 2),
                    "Prediction": result,
                    "Risk Level": risk,
                },
            )

            st.divider()
            st.header("Prediction Result")
            st.caption(f"Model used: {selected_model_name}")

            r1, r2, r3 = st.columns(3)
            r1.metric("Churn Probability", f"{probability:.2%}")
            r2.metric("Decision Threshold", f"{threshold:.2%}")
            r3.metric("Risk Band", risk)

            st.progress(probability)

            if prediction == 1:
                st.error("Prediction: Likely to churn")
                st.write(
                    "The estimated churn probability is at or above the "
                    "selected model's decision threshold."
                )
            else:
                st.success("Prediction: Likely to stay")
                st.write(
                    "The estimated churn probability is below the "
                    "selected model's decision threshold."
                )

            st.caption(
                "Risk bands are descriptive probability ranges: Low below 30%, "
                "Medium from 30% to below 60%, and High at 60% or above. "
                "The churn/stay prediction uses the model-specific decision threshold."
            )
            st.info(
                "This result is a machine-learning estimate based on the supplied "
                "customer information, not a guarantee of future behavior."
            )

        except Exception as error:
            st.error(f"Prediction could not be completed: {error}")


# =========================================================
# PREDICTION HISTORY
# =========================================================
with history_tab:
    st.header("Prediction History")
    st.markdown(
        '<p class="section-note">Predictions made during this app session.</p>',
        unsafe_allow_html=True,
    )

    if st.session_state.history:
        history_df = pd.DataFrame(st.session_state.history)
        h1, h2 = st.columns(2)
        h1.metric("Predictions in this session", len(history_df))
        churn_count = int((history_df["Prediction"] == "Likely to Churn").sum())
        h2.metric("Predicted as likely to churn", churn_count)

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True,
        )

        csv_data = history_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download History as CSV",
            data=csv_data,
            file_name="customer_churn_prediction_history.csv",
            mime="text/csv",
            use_container_width=True,
        )

        if st.button("Clear Session History", type="secondary"):
            st.session_state.history = []
            st.rerun()
    else:
        st.info(
            "No predictions have been recorded in this session yet. "
            "Run a prediction in the Predict Customer tab to see it here."
        )


# =========================================================
# ABOUT MODEL
# =========================================================
with about_tab:
    st.header("About This Project")
    st.markdown(
        """
        This application uses machine learning to estimate whether a
        telecommunications customer may discontinue their service.
        The goal is to help explore customer retention risk and understand
        the factors represented in customer account and service information.
        """
    )

    st.divider()
    st.subheader("Machine Learning Models")

    model_descriptions = {
        "Logistic Regression": "A linear classification model that estimates the probability of churn.",
        "Random Forest": "An ensemble of decision trees that combines multiple tree predictions.",
        "Gradient Boosting": "An ensemble method that builds trees sequentially to improve prediction errors.",
        "XGBoost": "A gradient-boosted tree implementation designed for efficient predictive modelling.",
    }

    for name, description in model_descriptions.items():
        with st.expander(name, expanded=(name == best_model_name)):
            st.write(description)

    st.divider()
    st.subheader("Project Configuration")

    info_col1, info_col2 = st.columns(2)
    with info_col1:
        st.write("**Dataset**")
        st.write("IBM Telco Customer Churn")
        st.write("**Best validation model**")
        st.write(best_model_name)
        st.write("**Model selection metric**")
        st.write("Validation PR-AUC")

    with info_col2:
        st.write("**Preprocessing**")
        st.write("Median imputation + StandardScaler for numeric features")
        st.write("Most-frequent imputation + OneHotEncoder for categorical features")
        st.write("**Decision threshold**")
        st.write("Selected per model using validation-set F1 score")

    st.divider()
    st.subheader("Evaluation Metrics")
    st.write(
        "- **Accuracy:** Overall proportion of correct predictions.\n"
        "- **Precision:** Proportion of predicted churners who actually churned.\n"
        "- **Recall:** Proportion of actual churners correctly identified.\n"
        "- **F1 Score:** Harmonic mean of precision and recall.\n"
        "- **ROC-AUC:** Ability to rank positive cases above negative cases across thresholds.\n"
        "- **PR-AUC:** Area under the precision-recall curve, useful when classes are imbalanced."
    )

    st.divider()
    st.subheader("Technology Stack")
    tech = st.columns(4)
    tech[0].markdown("**Python**\n\nCore language")
    tech[1].markdown("**Scikit-learn**\n\nPreprocessing and ML")
    tech[2].markdown("**XGBoost**\n\nBoosted trees")
    tech[3].markdown("**Streamlit**\n\nInteractive dashboard")

    st.divider()
    st.caption(
        "Customer Churn Prediction System | Machine Learning Portfolio Project"
    )
