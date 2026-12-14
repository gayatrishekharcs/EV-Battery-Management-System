
import xgboost as xgb

print("Backend testing started!")

# Load SOH model
soh_model = xgb.XGBRegressor()
soh_model.load_model("models/SOH_XGBoost.json")

print("SOH model loaded successfully!")

# Load RUL model
rul_model = xgb.XGBRegressor()
rul_model.load_model("models/RUL_XGBoost.json")

print("RUL model loaded successfully!")

print("\nBoth models are working!")
