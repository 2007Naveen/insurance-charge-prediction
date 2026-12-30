# insurance-charge-prediction
# 🏥 Insurance Charge Prediction Using Machine Learning

An intelligent machine learning application that predicts individual medical insurance charges based on personal, demographic, and lifestyle information. The project combines machine learning, feature engineering, model comparison, and an interactive Streamlit dashboard to provide estimated insurance charges.

---

## 📌 Project Overview

Medical insurance charges vary depending on several factors, including age, BMI, smoking habits, number of children, gender, and geographical region.

Predicting these charges manually can be difficult because multiple factors influence the final cost.

This project uses Machine Learning algorithms to analyze historical insurance data and predict estimated medical insurance charges based on user-provided information.

The application also provides model performance comparisons and visual insights through an interactive dashboard.

## 🎯 Problem Statement

Traditional insurance charge estimation depends on multiple personal and lifestyle factors. Inaccurate estimations can make it difficult to understand potential insurance expenses.

The objective of this project is to develop a machine learning-based prediction system that:

- Analyzes historical insurance information.
- Identifies important factors influencing insurance charges.
- Predicts estimated insurance costs.
- Compares different machine learning models.
- Provides an easy-to-use interactive dashboard.

## 💡 Key Features

- **Insurance Charge Prediction:** Predict estimated insurance charges using a trained ML model.
- **Interactive Dashboard:** User-friendly Streamlit interface.
- **Model Comparison:** Compare multiple trained regression models.
- **Feature Engineering:** Create additional features to improve prediction performance.
- **Performance Evaluation:** Evaluate models using R², MAE, and RMSE.
- **Model Metrics:** Display the performance of trained models.
- **Prediction Results:** Present estimated insurance charges based on user inputs.

## 🖥️ Frontend

The frontend is developed using **Streamlit**, providing an interactive web-based interface.

### Frontend Technologies

| Technology | Purpose |
|---|---|
| Python | Application programming |
| Streamlit | Web dashboard |
| HTML/CSS | Interface styling |
| Pandas | Displaying tabular data |
| Plotly | Interactive visualizations |
| Matplotlib | Data visualization |

### Dashboard Modules

1. Dashboard – Overview of the insurance prediction system.
2. Insurance Prediction – User input and predicted insurance charges.
3. AI Training Assistant – Training-related interface.
4. Model Comparison – Comparison of trained ML models.
5. Training History – Training and experiment information.

## ⚙️ Backend

The backend is implemented using Python and Scikit-learn.

The trained machine learning model is loaded using Joblib and used to generate predictions.

### Backend Technologies

| Technology | Purpose |
|---|---|
| Python | Backend programming |
| Scikit-learn | Machine Learning |
| NumPy | Numerical operations |
| Pandas | Data processing |
| Joblib | Saving and loading trained models |
| JSON | Model performance metrics |

**Architecture:** The current application uses Streamlit and Python for both the user interface and model inference. It does not require a separate Node.js or REST API server.

## 🤖 Machine Learning Approach

This project focuses on regression-based machine learning because insurance charges are continuous numerical values.

### Algorithms and Experiments

- Gradient Boosting Regressor
- Hyperparameter tuning
- Feature engineering
- Baseline model evaluation
- Advanced Gradient Boosting optimization
- Feature-engineered Gradient Boosting model

### Feature Engineering

Additional features were created to help the model identify relationships between input variables.

**1. Age Group**

Categorizes individuals into different age ranges.

**2. BMI Category**

Classifies BMI into:
- Underweight
- Normal
- Overweight
- Obese

**3. BMI-Smoker Interaction**

Combines BMI and smoking status.

**4. Age-Smoker Interaction**

Combines age and smoking status.

These engineered features are used by the feature-engineered model.

## 📊 Dataset Information

Dataset: Medical Cost Personal Dataset (`insurance.csv`)

The dataset contains 1,338 records and 7 original columns.

| Feature | Description |
|---|---|
| age | Age of the individual |
| sex | Gender |
| bmi | Body Mass Index |
| children | Number of children |
| smoker | Smoking status |
| region | Residential region |
| charges | Medical insurance charges (target) |

**Target Variable:** `charges`

The model predicts insurance charges based on the input features.

## 🏆 Model Performance Comparison

The following results are from the reported model comparison experiments.

| Model | R² Score | MAE | RMSE |
|---|---:|---:|---:|
| Baseline Gradient Boosting | 0.9018 | 2514.88 | 4247.10 |
| Advanced Tuned Gradient Boosting | 0.9037 | 2466.29 | 4206.28 |
| Ultimate Gradient Boosting | 0.9037 | 2471.85 | 4207.46 |
| Ultra Feature Engineered Gradient Boosting | **0.9058** | **2382.37** | **4160.52** |

### Best Performing Model

**Ultra Feature Engineered Gradient Boosting**

- R² Score: 0.9058
- MAE: $2,382.37
- RMSE: $4,160.52

The best reported R² score is 0.9058 (90.58%).

*Note: R² is a regression evaluation score, not classification accuracy. These are experimental test results and not a guarantee of prediction accuracy for individual customers.*

## 🏗️ System Architecture

```text
                 USER
                   |
                   v
          STREAMLIT DASHBOARD
                   |
          +--------+--------+
          |                 |
          v                 v
    USER INPUT         MODEL COMPARISON
          |                 |
          v                 v
    DATA PROCESSING    CSV REPORT
          |
          v
    FEATURE ENGINEERING
          |
          v
    TRAINED ML MODEL
       (Joblib)
          |
          v
    PREDICTED INSURANCE
         CHARGES
          |
          v
    DISPLAY RESULTS
```

## 📁 Project Structure

```text
insurance-charge-prediction/
│
├── README.md
│
└── dashboard/
    │
    ├── app.py
    ├── requirements.txt
    ├── README.md
    │
    ├── assets/
    │   └── .gitkeep
    │
    ├── data/
    │   └── model_comparison_report.csv
    │
    ├── models/
    │   ├── insurance_model_feature_engineered.pkl
    │   └── feature_engineered_metrics.json
    │
    └── experiments/
        └── train_models.py
```

*The structure above represents the intended dashboard layout. Actual files may vary depending on the latest GitHub updates.*

## 💻 Installation and Setup

### Prerequisites

- Python 3.10 or later
- Git
- Visual Studio Code
- Internet connection for initial package installation

### Step 1: Clone the Repository

```bash
git clone https://github.com/2007Naveen/insurance-charge-prediction.git
```

### Step 2: Navigate to the Project

```bash
cd insurance-charge-prediction
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 4: Activate the Environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 5: Install Dependencies

```bash
pip install -r dashboard/requirements.txt
```

### Step 6: Run the Application

```bash
python -m streamlit run dashboard/app.py
```

The application will be available at:

```text
http://localhost:8501
```

## 🚀 Deployment

The application can be deployed using Streamlit Community Cloud.

1. Push the project to GitHub.
2. Open https://share.streamlit.io/
3. Sign in using GitHub.
4. Select the project repository.
5. Select the `dashboard` branch.
6. Set the main file path to:

```text
dashboard/app.py
```

7. Deploy the application.

After successful deployment, Streamlit provides a public application URL.

## 👥 Team Contributions

This project is developed collaboratively by three team members.

| Member | Responsibility | Contributions |
|---|---|---|
| Member 1 | Model Training | Data analysis, baseline model development and evaluation |
| Member 2 | Feature Engineering | Feature creation, hyperparameter tuning, model optimization and comparison |
| Member 3 | Dashboard Development | Streamlit frontend, model integration, prediction interface and deployment |

## 🔮 Future Enhancements

- More advanced regression algorithms.
- Explainable AI for understanding prediction factors.
- Feature importance visualization.
- Improved model optimization.
- Prediction history and downloadable reports.
- Additional datasets for broader evaluation.
- Cloud-based model monitoring.

## ⚠️ Disclaimer

This application is developed for educational and research purposes. Predicted insurance charges are estimates based on the trained model and historical dataset. They should not be considered official insurance quotations or financial advice.

## 📜 License

This project is intended for educational and academic purposes.

---

**Developed as a collaborative Machine Learning project.**  
**Project:** Insurance Charge Prediction Using Machine Learning  
**Repository:** [GitHub – Insurance Charge Prediction](https://github.com/2007Naveen/insurance-charge-prediction)
