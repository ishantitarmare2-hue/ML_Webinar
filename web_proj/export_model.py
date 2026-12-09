"""
Step 1: train the model (fare_model.py, unchanged) and save it to one file.
Run once:  python export_model.py      ->  creates fare_model.joblib
"""
import joblib
import fare_model as fm        # running the import trains everything in fare_model.py

joblib.dump({
    "model": fm.model,         # LinearRegression with its 10 weights
    "scaler": fm.scaler,       # StandardScaler (train mean & std)
    "enc": fm.enc,             # OneHotEncoder (train categories)
    "num": fm.num,
    "cat": fm.cat,
    "binary": fm.binary,
}, "fare_model.joblib")

print("\nSaved -> fare_model.joblib")
