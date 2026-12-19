"""Shared data preparation, training and inference for the student predictor."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix,
    mean_absolute_error, mean_squared_error, roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "student-mat.csv"
ARTIFACT = ROOT / "artifacts" / "models.joblib"
FEATURES = ["studytime", "failures", "absences", "activities", "freetime", "goout"]
BOUNDS = {
    "studytime": (1, 4), "failures": (0, 4), "absences": (0, 93),
    "activities": (0, 1), "freetime": (1, 5), "goout": (1, 5),
}
SEED = 42
PASS_MARK = 10


def load_data(path=DATA):
    """Read the UCI math subset and encode its binary activity field."""
    raw = pd.read_csv(path, sep=";")
    X = raw[FEATURES].copy()
    X["activities"] = X["activities"].map({"no": 0, "yes": 1})
    X = X.apply(pd.to_numeric, errors="raise")
    for name, (low, high) in BOUNDS.items():
        if X[name].isna().any() or not X[name].between(low, high).all():
            raise ValueError(f"Invalid values in {name}")
    y = pd.to_numeric(raw["G3"], errors="raise")
    if y.isna().any() or not y.between(0, 20).all():
        raise ValueError("Invalid final grades")
    return X, y


def input_frame(values):
    """Validate a single prediction request using the same feature schema."""
    if set(values) != set(FEATURES):
        raise ValueError("Provide exactly the supported features")
    for name, (low, high) in BOUNDS.items():
        value = values[name]
        if not isinstance(value, (int, np.integer)) or not low <= value <= high:
            raise ValueError(f"{name} must be an integer from {low} to {high}")
    return pd.DataFrame([values], columns=FEATURES)


def train(path=DATA):
    X, grades = load_data(path)
    return train_arrays(X, grades)


def train_arrays(X, grades):
    """Evaluate a dataset with the same reproducible split and model selection."""
    passed = (grades >= PASS_MARK).astype(int)
    train_idx, test_idx = train_test_split(
        np.arange(len(X)), test_size=0.2, random_state=SEED, stratify=passed,
    )
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = grades.iloc[train_idx], grades.iloc[test_idx]
    p_train, p_test = passed.iloc[train_idx], passed.iloc[test_idx]
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(X_train, p_train))
    regressors = {
        "Mean baseline": DummyRegressor(strategy="mean"),
        "Linear regression": make_pipeline(StandardScaler(), LinearRegression()),
        "Random forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=4, random_state=SEED, n_jobs=1),
    }
    classifiers = {
        "Majority baseline": DummyClassifier(strategy="prior"),
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED)),
        "Random forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=4, class_weight="balanced", random_state=SEED, n_jobs=1),
    }
    regression, classification = {}, {}
    fitted_reg, fitted_clf = {}, {}
    for name, model in regressors.items():
        cv = -cross_val_score(model, X_train, y_train, cv=folds, scoring="neg_mean_absolute_error").mean()
        fitted = clone(model).fit(X_train, y_train)
        pred = fitted.predict(X_test)
        regression[name] = {
            "cv_mae": float(cv), "test_mae": float(mean_absolute_error(y_test, pred)),
            "test_rmse": float(np.sqrt(mean_squared_error(y_test, pred))),
        }
        fitted_reg[name] = fitted
    for name, model in classifiers.items():
        cv = cross_val_score(model, X_train, p_train, cv=folds, scoring="balanced_accuracy").mean()
        fitted = clone(model).fit(X_train, p_train)
        pred = fitted.predict(X_test)
        prob = fitted.predict_proba(X_test)[:, 1]
        classification[name] = {
            "cv_balanced_accuracy": float(cv),
            "test_accuracy": float(accuracy_score(p_test, pred)),
            "test_balanced_accuracy": float(balanced_accuracy_score(p_test, pred)),
            "test_roc_auc": float(roc_auc_score(p_test, prob)),
            "confusion_matrix": confusion_matrix(p_test, pred, labels=[0, 1]).tolist(),
        }
        fitted_clf[name] = fitted
    # Select using training folds only. The mean baseline is for comparison.
    best_reg = min((n for n in regressors if n != "Mean baseline"), key=lambda n: regression[n]["cv_mae"])
    best_clf = max((n for n in classifiers if n != "Majority baseline"),
                   key=lambda n: classification[n]["cv_balanced_accuracy"])
    importance = permutation_importance(
        fitted_reg[best_reg], X_test, y_test, scoring="neg_mean_absolute_error",
        n_repeats=10, random_state=SEED,
    )
    metrics = {
        "rows": len(X), "train_rows": len(train_idx), "test_rows": len(test_idx),
        "selected_regressor": best_reg, "selected_classifier": best_clf,
        "regression": regression, "classification": classification,
        "permutation_mae_increase": dict(zip(X.columns, importance.importances_mean.tolist())),
    }
    return {"regressor": fitted_reg[best_reg], "classifier": fitted_clf[best_clf], "metrics": metrics}


def save_bundle(bundle, path=ARTIFACT):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
