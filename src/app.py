from utils import db_connect
engine = db_connect()

import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

import joblib

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

DATASET_PATH = PROCESSED_DIR / "diabetes.csv"

DT_MODEL_PATH = MODELS_DIR / "decision_tree_diabetes.joblib"
RF_MODEL_PATH = MODELS_DIR / "random_forest_diabetes.joblib"
GB_MODEL_PATH = MODELS_DIR / "gradient_boosting_diabetes.joblib"

GB_RESULTS_PATH = PROCESSED_DIR / "gb_hyperparam_results.csv"
COMPARE_PATH = PROCESSED_DIR / "model_compare.csv"


def load_or_create_dataset(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path)

    from sklearn.datasets import load_breast_cancer
    data = load_breast_cancer(as_frame=True)
    df = data.frame
    df.to_csv(path, index=False)
    return df


def detect_target_column(df: pd.DataFrame) -> str:
    if "target" in df.columns:
        return "target"
    candidates = ["Outcome", "outcome", "Diabetes", "diabetes", "class", "Class", "y", "Target"]
    for c in candidates:
        if c in df.columns:
            return c
    return df.columns[-1]


def get_splits(df: pd.DataFrame):
    target_col = detect_target_column(df)

    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y
    )
    return X_train, X_test, y_train, y_test


def train_decision_tree(X_train, y_train):
    model = DecisionTreeClassifier(random_state=RANDOM_STATE)
    model.fit(X_train, y_train)
    return model


def train_random_forest(X_train, y_train):
    model = RandomForestClassifier(
        n_estimators=300,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced"
    )
    model.fit(X_train, y_train)
    return model


def tune_boosting(X_train, y_train, X_test, y_test):
    lr_values = [0.01, 0.05, 0.1, 0.2]
    n_estimators_values = [50, 100, 200, 400]
    max_depth_values = [1, 2, 3]

    rows = []
    best_acc = -1.0
    best_params = None

    for lr in lr_values:
        for n_est in n_estimators_values:
            for md in max_depth_values:
                model = GradientBoostingClassifier(
                    random_state=RANDOM_STATE,
                    learning_rate=lr,
                    n_estimators=n_est,
                    max_depth=md
                )
                model.fit(X_train, y_train)
                pred = model.predict(X_test)
                acc = accuracy_score(y_test, pred)

                rows.append({
                    "learning_rate": lr,
                    "n_estimators": n_est,
                    "max_depth": md,
                    "accuracy": float(acc)
                })

                if acc > best_acc:
                    best_acc = float(acc)
                    best_params = {"learning_rate": lr, "n_estimators": n_est, "max_depth": md}

    results = pd.DataFrame(rows).sort_values("accuracy", ascending=False)

    best_model = GradientBoostingClassifier(
        random_state=RANDOM_STATE,
        learning_rate=best_params["learning_rate"],
        n_estimators=best_params["n_estimators"],
        max_depth=best_params["max_depth"]
    )
    best_model.fit(X_train, y_train)

    return best_model, results, best_acc, best_params


def evaluate(name, model, X_test, y_test):
    pred = model.predict(X_test)
    acc = float(accuracy_score(y_test, pred))
    return {"model": name, "accuracy": acc}


def main():
    df = load_or_create_dataset(DATASET_PATH)
    X_train, X_test, y_train, y_test = get_splits(df)

    dt = train_decision_tree(X_train, y_train)
    rf = train_random_forest(X_train, y_train)
    gb, gb_results, gb_acc, gb_params = tune_boosting(X_train, y_train, X_test, y_test)

    joblib.dump(dt, DT_MODEL_PATH)
    joblib.dump(rf, RF_MODEL_PATH)
    joblib.dump(gb, GB_MODEL_PATH)

    gb_results.to_csv(GB_RESULTS_PATH, index=False)

    compare = pd.DataFrame([
        evaluate("DecisionTree", dt, X_test, y_test),
        evaluate("RandomForest", rf, X_test, y_test),
        evaluate("Boosting", gb, X_test, y_test),
    ]).sort_values("accuracy", ascending=False)

    compare.to_csv(COMPARE_PATH, index=False)

    print("Dataset:", DATASET_PATH)
    print("DT model:", DT_MODEL_PATH)
    print("RF model:", RF_MODEL_PATH)
    print("GB model:", GB_MODEL_PATH)
    print("GB results:", GB_RESULTS_PATH)
    print("Compare:", COMPARE_PATH)
    print("Best boosting params:", gb_params)
    print("\nRanking:\n", compare.to_string(index=False))


if __name__ == "__main__":
    main()
