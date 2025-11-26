# 🚦 Road Accident Risk Predictor (Weather + Traffic)

This project predicts the risk of a road accident based on **weather and traffic conditions** using a simple Machine Learning model.  
It uses features like **rainfall, visibility, time of day, and traffic density** to estimate whether the accident risk is **Low, Medium, or High**.

This is a beginner-friendly, resume-level project that still looks impressive and practical.

---

## 📌 Problem Statement

Road accidents are heavily influenced by environmental and traffic conditions.  
The goal of this project is to build a basic ML model that:

- Takes **real-time like inputs**:
  - Rainfall (mm)  
  - Visibility (km)  
  - Time of day (Night/Morning/Afternoon/Evening)  
  - Traffic density (0–100)
- Predicts the **probability of high accident risk**
- Classifies the risk into: **LOW / MEDIUM / HIGH**

This model can be a starting point for smart traffic management or route planning systems.

---

## 🧠 Tech Stack

- **Language:** Python  
- **Libraries:**
  - `numpy`
  - `pandas`
  - `scikit-learn` (LogisticRegression, train_test_split, metrics)
  - `warnings` (optional, to hide warnings)

No external dataset is required.  
The project **generates synthetic data programmatically**, which makes it very easy to run.

---

## 📂 How It Works

1. **Synthetic Dataset Creation**
   - Randomly generates values for:
     - Rainfall (0–50 mm)
     - Visibility (0.2–10 km)
     - Time of day (0 = Night, 1 = Morning, 2 = Afternoon, 3 = Evening)
     - Traffic density (0–100)
   - A custom formula combines these features into a **risk score**.
   - The top ~40% highest risk scores are labeled as **high risk (1)**, others as **low/medium risk (0)**.

2. **Model Training**
   - Splits data into **train** and **test** sets.
   - Trains a **Logistic Regression** model on:
     - `rainfall_mm`
     - `visibility_km`
     - `time_of_day`
     - `traffic_density`
   - Evaluates using:
     - Accuracy
     - Classification report (Precision, Recall, F1-score)

3. **Real-Time Prediction**
   - Asks the user to input:
     - Rainfall (mm)
     - Visibility (km)
     - Time of day (Night/Morning/Afternoon/Evening)
     - Traffic density (0–100)
   - Converts inputs into model features.
   - Predicts probability of high risk.
   - Maps probability to:
     - `< 30%` → **LOW**
     - `30%–70%` → **MEDIUM**
     - `> 70%` → **HIGH**

---

## 🚀 How to Run the Project

### 1️⃣ Install Dependencies

```bash
pip install numpy pandas scikit-learn
