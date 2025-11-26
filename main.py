# ============================================
# Real-Time Road Accident Risk Predictor
# Features: Rainfall, Visibility, Time of Day, Traffic Density
# Model: Logistic Regression (Binary Classification)
# ============================================

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# -----------------------------
# 1. Synthetic Dataset Creation
# -----------------------------

# Number of samples
n_samples = 1000
rng = np.random.default_rng(42)

# Feature 1: Rainfall (mm) - 0 to 50
rainfall = rng.uniform(0, 50, n_samples)

# Feature 2: Visibility (km) - 0.2 to 10
visibility = rng.uniform(0.2, 10, n_samples)

# Feature 3: Time of day (0 = Night, 1 = Morning, 2 = Afternoon, 3 = Evening)
time_of_day = rng.integers(0, 4, n_samples)

# Feature 4: Traffic density (0 to 100, 0 = very low, 100 = very high)
traffic_density = rng.uniform(0, 100, n_samples)

# We design a "risk score" rule to generate labels
# Higher rainfall, lower visibility, peak time, higher traffic -> higher risk

# Map time_of_day to risk factor
# Night (0)  -> 0.5
# Morning (1)-> 0.7
# Afternoon(2)-> 0.6
# Evening(3)-> 0.9
time_risk_factor = np.select(
    [
        time_of_day == 0,
        time_of_day == 1,
        time_of_day == 2,
        time_of_day == 3
    ],
    [0.5, 0.7, 0.6, 0.9]
)

# Basic risk score formula
risk_score = (
    0.05 * rainfall +         # more rain -> more risk
    -0.4 * visibility +       # less visibility -> more risk
    0.8 * time_risk_factor +  # evening/night -> more risk
    0.03 * traffic_density    # more traffic -> more risk
)

# Add some noise
noise = rng.normal(0, 1, n_samples)
risk_score = risk_score + noise

# Convert risk_score into binary label: 1 = HIGH RISK, 0 = LOW/MEDIUM
# Threshold chosen roughly
threshold = np.percentile(risk_score, 60)  # top 40% = high risk
accident_risk = (risk_score > threshold).astype(int)

# Create DataFrame
df = pd.DataFrame({
    "rainfall_mm": rainfall,
    "visibility_km": visibility,
    "time_of_day": time_of_day,
    "traffic_density": traffic_density,
    "high_risk": accident_risk
})

print("Sample of generated dataset:")
print(df.head())

# -----------------------------------
# 2. Train-Test Split & Model Training
# -----------------------------------

X = df[["rainfall_mm", "visibility_km", "time_of_day", "traffic_density"]]
y = df["high_risk"]  # 1 = high risk, 0 = low/medium

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nModel Accuracy on Test Data: {:.2f}%".format(accuracy_score(y_test, y_pred) * 100))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# ----------------------------------
# 3. Real-Time Prediction Function
# ----------------------------------

def get_time_of_day_code(label: str) -> int:
    """
    Convert human-readable time label to numeric code.
    """
    label = label.strip().lower()
    if label in ["night", "n"]:
        return 0
    elif label in ["morning", "m"]:
        return 1
    elif label in ["afternoon", "a"]:
        return 2
    elif label in ["evening", "e"]:
        return 3
    else:
        print("Invalid time of day entered. Defaulting to 'Evening'.")
        return 3

def interpret_risk(prob: float) -> str:
    """
    Convert probability into a label for the user.
    """
    if prob < 0.3:
        return "LOW"
    elif prob < 0.7:
        return "MEDIUM"
    else:
        return "HIGH"

print("\n-------------------------------")
print(" Real-Time Accident Risk Check ")
print("-------------------------------")

try:
    # Take user inputs
    rainfall_input = float(input("Enter rainfall (in mm, e.g., 0 to 50): "))
    visibility_input = float(input("Enter visibility (in km, e.g., 0.2 to 10): "))
    time_label = input("Enter time of day (Night/Morning/Afternoon/Evening): ")
    traffic_input = float(input("Enter traffic density (0 = very low, 100 = very high): "))

    time_code = get_time_of_day_code(time_label)

    # Create input array
    user_features = np.array([[rainfall_input, visibility_input, time_code, traffic_input]])

    # Predict probability of high risk
    prob_high_risk = model.predict_proba(user_features)[0][1]

    risk_level = interpret_risk(prob_high_risk)

    print("\nEstimated Probability of HIGH Accident Risk: {:.2f}%".format(prob_high_risk * 100))
    print("Overall Risk Level:", risk_level)

except Exception as e:
    print("Error in input or prediction:", e)

