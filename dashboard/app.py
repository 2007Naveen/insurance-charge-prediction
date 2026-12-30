import json
import joblib
from pathlib import Path

import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "models" / "insurance_model_feature_engineered.pkl"
METRICS_PATH = Path(__file__).parent / "models" / "feature_engineered_metrics.json"

st.set_page_config(
    page_title="Insurance AI Predictor",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_insurance_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_model_metrics():
    with METRICS_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


# ---------- RATEBOOK INSPIRED DESIGN ----------

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=DM+Serif+Display&display=swap');

    .stApp {
        background-color: #F7F6F1;
        color: #202820;
        font-family: 'DM Sans', sans-serif;
    }

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    h1, h2, h3 {
        color: #202820 !important;
        font-family: 'DM Serif Display', Georgia, serif !important;
        font-weight: 400 !important;
    }

    [data-testid="stSidebar"] {
        background-color: #EEEFE8;
        border-right: 1px solid #DCDDD4;
    }

    [data-testid="stSidebar"] * {
        color: #28372D;
    }

    .main-title {
        font-family: 'DM Serif Display', Georgia, serif;
        font-size: 42px;
        color: #202820;
        font-weight: 400;
    }

    .subtitle {
        font-size: 15px;
        color: #737B70;
    }

    .metric-card {
        background: #FFFFFF;
        padding: 22px;
        border-radius: 8px;
        border: 1px solid #E2E2D9;
    }

    div[data-testid="stMetric"] {
        background: #FFFFFF;
        padding: 18px;
        border: 1px solid #E2E2D9;
        border-radius: 8px;
    }

    div[data-testid="stMetricValue"] {
        color: #243B30;
    }

    .stButton > button {
        background-color: #294536;
        color: white;
        border: none;
        border-radius: 6px;
        padding: 10px 20px;
        font-weight: 600;
    }

    .stButton > button:hover {
        background-color: #3D614A;
        color: white;
        border: none;
    }

    input, textarea {
        background-color: #FFFFFF !important;
        border-radius: 6px !important;
    }

    [data-testid="stDataFrame"] {
        background: #FFFFFF;
        border: 1px solid #E2E2D9;
        border-radius: 8px;
    }

    hr {
        border-color: #DCDDD4;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.sidebar.title("🏥 Insurance AI")
st.sidebar.caption("Machine Learning Platform")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Insurance Prediction",
        "AI Training Assistant",
        "Model Comparison",
        "Training History",
    ],
)

st.sidebar.divider()
st.sidebar.caption("Insurance Charge Prediction v1.0")

if page == "Dashboard":
    st.markdown(
        '<div class="main-title">Insurance AI Dashboard</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="subtitle">Intelligent Insurance Charge Prediction Platform</div>',
        unsafe_allow_html=True,
    )
    st.divider()

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Current Best R²", "90.37%", "Baseline comparison")
    with col2:
        st.metric("ML Algorithms", "5+", "Experiment support")
    with col3:
        st.metric("Dataset Records", "1,337", "Cleaned records")
    with col4:
        st.metric("Model Status", "Ready", "Existing models")

    if MODEL_PATH.is_file():
        load_insurance_model()
        st.success("Trained Insurance ML Model Loaded Successfully")
    else:
        st.error(f"Model file not found: {MODEL_PATH}")

    if METRICS_PATH.is_file():
        metrics = load_model_metrics()

        st.subheader("Final Feature-Engineered Model Performance")
        st.json(metrics)
    else:
        st.error(f"Metrics file not found: {METRICS_PATH}")

    st.subheader("Project Overview")
    st.write(
        """
        This platform predicts medical insurance charges using
        machine learning algorithms.

        It also provides an experimental environment to train,
        tune and compare different regression models.
        """
    )

    left, right = st.columns(2)
    with left:
        st.markdown("### Existing Model")
        st.info("Advanced Gradient Boosting – R²: 90.37%")
    with right:
        st.markdown("### AI Training Engine")
        st.info("Automatic ML experimentation – Coming next")

    st.subheader("Platform Features")
    st.write(
        """
        - Insurance charge prediction
        - AI-assisted training configuration
        - Automated hyperparameter tuning
        - Model performance comparison
        - Experiment history
        - Best model selection
        """
    )

elif page == "Insurance Prediction":
    st.title("Insurance Charge Prediction")
    st.write("Enter customer information to estimate the annual insurance charge.")

    with st.form("insurance_prediction_form"):
        col1, col2 = st.columns(2)
        with col1:
            age = st.number_input("Age", min_value=18, max_value=100, value=30)
            bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=25.0)
            children = st.number_input(
                "Number of Children", min_value=0, max_value=10, value=0
            )
        with col2:
            sex = st.selectbox("Sex", ["male", "female"])
            smoker = st.selectbox("Smoker", ["no", "yes"])
            region = st.selectbox(
                "Region",
                ["southwest", "southeast", "northwest", "northeast"],
            )

        submitted = st.form_submit_button("Predict Insurance Charges")

    if submitted:
        customer = pd.DataFrame(
            [
                {
                    "age": age,
                    "sex": sex,
                    "bmi": bmi,
                    "children": children,
                    "smoker": smoker,
                    "region": region,
                }
            ],
            columns=["age", "sex", "bmi", "children", "smoker", "region"],
        )
        predicted_charge = float(load_insurance_model().predict(customer)[0])
        st.metric("Predicted Annual Insurance Charge", f"${predicted_charge:,.2f}")
        st.caption("Estimate generated by the trained Gradient Boosting pipeline.")

elif page == "AI Training Assistant":
    st.title("AI Training Assistant")
    st.write("Describe the ML experiment you want to perform.")
    prompt = st.text_area(
        "Enter your training instruction",
        placeholder="Example: Improve R² using Random Forest and XGBoost.",
    )

    if st.button("Generate Training Configuration"):
        if prompt.strip():
            st.success("Prompt received!")
            st.write("Training configuration engine will be implemented next.")
            st.code(prompt)
        else:
            st.warning("Please enter a training instruction.")

elif page == "Model Comparison":
    st.title("Model Comparison")
    st.write("Performance comparison of trained insurance prediction models")

    csv_path = Path(__file__).parent / "data" / "model_comparison_report.csv"

    if csv_path.exists():
        df = pd.read_csv(csv_path)

        st.subheader("Model Comparison Report")
        st.dataframe(df, use_container_width=True)
        st.success("Final model comparison report loaded successfully!")

        st.download_button(
            label="Download Comparison Report",
            data=df.to_csv(index=False),
            file_name="model_comparison_report.csv",
            mime="text/csv",
        )
    else:
        st.error("Comparison report not found. Check dashboard/data folder.")

elif page == "Training History":
    st.title("Training Experiment History")
    st.info("Experiment tracking will be connected to the training engine next.")
    st.write("No new dashboard experiments recorded yet.")