from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)

def main(n=1800, seed=42):
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 86, n)
    gender = rng.choice(["Female", "Male"], n)
    bmi = np.clip(rng.normal(27.5, 5.2, n), 16, 48).round(1)
    glucose = np.clip(rng.normal(112, 28, n), 65, 240).round(0).astype(int)
    systolic_bp = np.clip(rng.normal(126, 18, n), 85, 210).round(0).astype(int)
    diastolic_bp = np.clip(rng.normal(81, 12, n), 50, 130).round(0).astype(int)
    activity = rng.choice(["Low", "Moderate", "High"], n, p=[0.35, 0.45, 0.20])
    smoking = rng.choice(["No", "Yes"], n, p=[0.78, 0.22])
    family_history = rng.choice(["No", "Yes"], n, p=[0.68, 0.32])

    # Synthetic label for teaching only; it is not derived from clinical guidance.
    logit = (
        -5.1 + 0.035 * (age - 40) + 0.075 * (bmi - 25)
        + 0.022 * (glucose - 100) + 0.010 * (systolic_bp - 120)
        + 0.75 * (family_history == "Yes")
        + 0.28 * (smoking == "Yes")
        - 0.35 * (activity == "High")
    )
    probability = 1 / (1 + np.exp(-logit))
    outcome = rng.binomial(1, probability)

    df = pd.DataFrame({
        "patient_id": [f"SYN{i:05d}" for i in range(1, n + 1)],
        "age": age,
        "gender": gender,
        "bmi": bmi,
        "glucose": glucose,
        "systolic_bp": systolic_bp,
        "diastolic_bp": diastolic_bp,
        "physical_activity": activity,
        "smoking_status": smoking,
        "family_history": family_history,
        "educational_demo_outcome": outcome
    })
    df["age_group"] = pd.cut(
        df["age"], bins=[17, 29, 44, 59, 120],
        labels=["18-29", "30-44", "45-59", "60+"]
    ).astype(str)
    df["bmi_category"] = pd.cut(
        df["bmi"], bins=[0, 18.5, 25, 30, 100],
        labels=["Below 18.5", "18.5-24.9", "25-29.9", "30+"]
    ).astype(str)
    df["bp_category"] = np.where(
        df["systolic_bp"] >= 140, "Higher systolic (140+)",
        np.where(df["systolic_bp"] >= 130, "Elevated systolic (130-139)", "Below 130")
    )
    out = DATA_DIR / "synthetic_healthcare_data.csv"
    df.to_csv(out, index=False)
    print(f"Created {out} with {len(df)} synthetic records.")

if __name__ == "__main__":
    main()
