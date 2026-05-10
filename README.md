# 📉 Customer Churn Prediction
### Machine Learning Web Application — TYBSc Computer Science Project

## 🎯 About the Project

This project predicts whether a telecom customer is likely to **churn (leave)** or **stay** using Machine Learning. A **Logistic Regression** model is trained on the Telco Customer Churn dataset and deployed as an interactive web app built with Streamlit.

The goal is to help businesses identify at-risk customers early so they can take action to retain them — saving revenue and improving customer satisfaction.

---

## 🖥️ App Overview

The web app is divided into 4 tabs:

- 📊 **Dashboard** — Shows total customers, churn rate, average charges, and churn distribution charts
- 📈 **Visualizations** — Shows 6 data analysis charts including feature vs churn, correlation heatmap, confusion matrix, feature importance, and risk segmentation
- 🔮 **Predictions** — Run the model on any dataset and download the results as CSV
- 📝 **Conclusion** — Auto-generated conclusion report with insights and recommendations based on the actual prediction results

---

## 📁 Project Structure

```
churn_project/
│
├── train_model.py          ← Trains and saves the ML model (run once by developer)
├── app.py                  ← The main Streamlit web app
├── requirements.txt        ← All required Python libraries
└── README.md               ← This file
```

---

## ⚙️ Setup and Installation

### 1️⃣ Install Python

Make sure **Python 3.8 or above** is installed on your computer.
Download from → https://www.python.org/downloads/

---

### 2️⃣ Install Required Libraries

Open your terminal or command prompt inside the project folder and run:

```bash
pip install -r requirements.txt
```

This installs the following libraries:
- **pandas** — data loading and manipulation
- **numpy** — numerical operations
- **matplotlib** — drawing charts and graphs
- **seaborn** — correlation heatmap
- **scikit-learn** — machine learning model, preprocessing, and metrics
- **joblib** — saving and loading the trained model
- **streamlit** — building the web app UI

---

### 3️⃣ Launch the Web App

```bash
streamlit run app.py
```

Your browser will automatically open at → `http://localhost:8501`

That's it. No dataset download needed. No manual training needed. Everything is handled inside the app.

---

## 🚀 How to Use the App

When the app opens, you will see two buttons at the top:

### Option A — Demo Mode (No file needed)

Click **▶ Try Sample Data** to instantly load 20 built-in demo customers.
The app already has a pre-trained model ready, so you can click **Predict Churn for All Sample Customers** right away and see results immediately.
This mode is perfect for exploring the app without any dataset.

### Option B — Upload Your Own Dataset

Click **⬆ Upload Your Dataset** and upload any CSV file that matches the Telco Customer Churn format.
The app will read your file, preprocess it automatically, and make it ready for prediction.
Go to the **Predictions** tab and click **Predict Churn for All Customers**.
After predictions are complete, go to the **Conclusion** tab for the full auto-generated report.
Download either the **Predictions CSV** or the **Predictions + Conclusion CSV** from either tab.

> 💡 You can get a sample dataset from Kaggle:
> https://www.kaggle.com/datasets/blastchar/telco-customer-churn

---

## 📋 Required CSV Column Format (for Upload Mode)

The uploaded CSV must contain these 19 columns:

- `gender` — Male or Female
- `SeniorCitizen` — 1 for senior citizen, 0 for not
- `Partner` — Yes or No
- `Dependents` — Yes or No
- `tenure` — number of months the customer has been with the company
- `PhoneService` — Yes or No
- `MultipleLines` — Yes, No, or No phone service
- `InternetService` — DSL, Fiber optic, or No
- `OnlineSecurity` — Yes, No, or No internet service
- `OnlineBackup` — Yes, No, or No internet service
- `DeviceProtection` — Yes, No, or No internet service
- `TechSupport` — Yes, No, or No internet service
- `StreamingTV` — Yes, No, or No internet service
- `StreamingMovies` — Yes, No, or No internet service
- `Contract` — Month-to-month, One year, or Two year
- `PaperlessBilling` — Yes or No
- `PaymentMethod` — Electronic check, Mailed check, Bank transfer (automatic), or Credit card (automatic)
- `MonthlyCharges` — monthly bill amount in dollars
- `TotalCharges` — total amount the customer has paid so far

> **Note:** `customerID` and `Churn` columns are automatically ignored if present in the uploaded file.

---

## 🤖 How the Model Makes a Decision

**Step 1 — Training (done once by the developer):**
The model is trained on historical customer data where the churn outcome is already known. It learns which features like tenure, monthly charges, and contract type are strong predictors of churn. Each feature is assigned a weight based on how much it influences the prediction. The trained model is saved as `best_model.pkl` and loaded automatically when the app starts.

**Step 2 — Prediction:**
For each customer in the uploaded file, Logistic Regression calculates a probability score between 0 and 1 using a weighted formula across all input features.

**Step 3 — Decision (Threshold = 0.5):**
- If probability **≥ 0.5** → Predicted as **Churn**
- If probability **< 0.5** → Predicted as **Stay**

**Step 4 — Risk Segmentation:**
- 🔴 **High Risk** — churn probability ≥ 70% (needs immediate action)
- 🟠 **Medium Risk** — churn probability between 40% and 69%
- 🟢 **Low Risk** — churn probability below 40% (loyal customer)

---

## 🛠️ Tools and Technologies Used

- **Python** — main programming language
- **Pandas** — data loading and manipulation
- **NumPy** — numerical operations
- **Matplotlib** — charts and graphs
- **Seaborn** — correlation heatmap visualization
- **Scikit-learn** — Logistic Regression, LabelEncoder, StandardScaler, Pipeline, and all evaluation metrics
- **Joblib** — saving and loading the trained model file
- **Streamlit** — complete web app frontend and UI

---

## ⚠️ Common Errors and Fixes

**ModuleNotFoundError**
Run `pip install -r requirements.txt` to install all missing libraries.

**FileNotFoundError: best_model.pkl not found**
This means the model was never trained. Run `python train_model.py` once to generate the model file. After that, the app will always load it automatically.

**Uploaded CSV gives an error during prediction**
Make sure the uploaded file contains all 19 required columns listed above. Column names must match exactly including capitalization.

**CSV download shows garbled characters**
This is already fixed. The download uses plain text labels `Churn` and `Stay` instead of emoji characters.

