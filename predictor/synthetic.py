"""Reproducible simulated student lifestyle data for demonstration only."""
import numpy as np
import pandas as pd

from predictor.model import ROOT, train_arrays

DATA = ROOT / "data" / "student_lifestyle_synthetic.csv"
ARTIFACT = ROOT / "artifacts" / "synthetic_models.joblib"
FEATURES = ["study_hours", "sleep_hours", "attendance", "screen_hours", "social_hours", "stress_level"]
BOUNDS = {
    "study_hours": (0, 12), "sleep_hours": (3, 12), "attendance": (0, 100),
    "screen_hours": (0, 14), "social_hours": (0, 8), "stress_level": (1, 5),
}


def generate(n=2000, seed=42):
    """Simulate plausible habits and noisy grades using assumed relationships."""
    rng = np.random.default_rng(seed)
    study = np.round(np.clip(rng.normal(4, 1.8, n), 0, 12), 1)
    sleep = np.round(np.clip(rng.normal(7.2, 1.1, n), 3, 12), 1)
    attendance = np.round(np.clip(rng.normal(82, 12, n), 0, 100), 1)
    screen = np.round(np.clip(rng.normal(4.5, 2, n), 0, 14), 1)
    social = np.round(np.minimum(8, screen * rng.beta(2, 3, n)), 1)
    stress = np.clip(np.rint(rng.normal(3, 0.9, n) + (study - 4) * 0.12), 1, 5).astype(int)
    # These coefficients are assumptions for a simulation, not measured effects.
    grade = (11 + 0.65 * (study - 4) + 0.075 * (attendance - 82)
             - 0.30 * (sleep - 7.5) ** 2 - 0.20 * (screen - 4.5)
             - 0.15 * (social - 2) - 0.65 * (stress - 3)
             + rng.normal(0, 2.1, n))
    return pd.DataFrame({
        "study_hours": study, "sleep_hours": sleep, "attendance": attendance,
        "screen_hours": screen, "social_hours": social, "stress_level": stress,
        "marks": np.round(np.clip(grade, 0, 20), 1),
    })


def load_data(path=DATA):
    raw = pd.read_csv(path)
    X = raw[FEATURES].apply(pd.to_numeric, errors="raise")
    for name, (low, high) in BOUNDS.items():
        if X[name].isna().any() or not X[name].between(low, high).all():
            raise ValueError(f"Invalid values in {name}")
    grades = pd.to_numeric(raw["marks"], errors="raise")
    if grades.isna().any() or not grades.between(0, 20).all():
        raise ValueError("Invalid marks")
    return X, grades


def input_frame(values):
    if set(values) != set(FEATURES):
        raise ValueError("Provide exactly the supported features")
    for name, (low, high) in BOUNDS.items():
        if not low <= values[name] <= high:
            raise ValueError(f"{name} must be between {low} and {high}")
    if values["social_hours"] > values["screen_hours"]:
        raise ValueError("Social media time cannot exceed total screen time")
    return pd.DataFrame([values], columns=FEATURES)


def train():
    return train_arrays(*load_data())
