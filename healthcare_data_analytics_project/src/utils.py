from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "synthetic_healthcare_data.csv"
MODEL_PATH = ROOT / "models" / "diabetes_demo_model.joblib"
METRICS_PATH = ROOT / "models" / "model_metrics.json"

FEATURES = [
    "age", "bmi", "glucose", "systolic_bp", "diastolic_bp",
    "gender", "physical_activity", "smoking_status", "family_history"
]

def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Dataset not found. Run `python generate_data.py` first."
        )
    return pd.read_csv(DATA_PATH)
