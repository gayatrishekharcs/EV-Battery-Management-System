
import xgboost as xgb
import pandas as pd

print("EV Battery Prediction Started!")

# Load trained models
soh_model = xgb.XGBRegressor()
soh_model.load_model("models/SOH_XGBoost.json")

rul_model = xgb.XGBRegressor()
rul_model.load_model("models/RUL_XGBoost.json")

print("Models loaded successfully!")

# Read battery dataset
data = pd.read_csv("models/NASA_EV_Battery_Training_Data.csv")

# Features required by both models
features = [
    "Discharge_Cycle",
    "Average_Voltage",
    "Average_Current",
    "Average_Temperature"
]

# Select a valid dataset row
data = data.dropna(subset=features)
input_data = data[features].iloc[[0]]

print("\nBattery Input:")
print(input_data)

# Predict SOH and RUL
soh_prediction = soh_model.predict(input_data)
rul_prediction = rul_model.predict(input_data)

print("\nPREDICTION RESULTS")

print("Predicted SOH:", round(float(soh_prediction[0]), 2))
print("Predicted RUL:", round(float(rul_prediction[0]), 2))

print("\nPrediction completed successfully!")
