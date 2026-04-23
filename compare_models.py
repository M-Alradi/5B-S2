import argparse
import logging
import os
import sys

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
from joblib import dump
import matplotlib.pyplot as plt

from sklearn.dummy import DummyClassifier
from sklearn.calibration import CalibrationDisplay
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (PrecisionRecallDisplay, average_precision_score,
                             precision_score, recall_score,
                             f1_score, accuracy_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# ---------------- CONFIG ----------------
NUMERIC_FEATURES = ["tenure", "monthly_charges", "total_charges",
                    "num_support_calls", "senior_citizen",
                    "has_partner", "has_dependents", "contract_months"]

TARGET = "churned"

# ---------------- LOGGING ----------------
def setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s"
    )
    return logging.getLogger(__name__)

# ---------------- DATA ----------------
def load_data(path, logger):
    if not os.path.exists(path):
        logger.error(f"File not found: {path}")
        sys.exit(1)

    df = pd.read_csv(path)
    logger.info(f"Loaded data: {df.shape}")
    return df


def validate_data(df, logger):
    if TARGET not in df.columns:
        logger.error(f"Missing target column: {TARGET}")
        sys.exit(1)

    logger.info(f"Class distribution:\n{df[TARGET].value_counts(normalize=True)}")


def split_data(df, seed):
    X = df[NUMERIC_FEATURES]
    y = df[TARGET]

    return train_test_split(
        X, y,
        test_size=0.2,
        stratify=y,
        random_state=seed
    )

# ---------------- MODELS ----------------
def define_models(seed):
    return {
        "Dummy": Pipeline([
            ("scaler", "passthrough"),
            ("model", DummyClassifier())
        ]),
        "LR_default": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, random_state=seed))
        ]),
        "LR_balanced": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed))
        ]),
        "DT_depth5": Pipeline([
            ("scaler", "passthrough"),
            ("model", DecisionTreeClassifier(max_depth=5, random_state=seed))
        ]),
        "RF_default": Pipeline([
            ("scaler", "passthrough"),
            ("model", RandomForestClassifier(n_estimators=100, max_depth=10, random_state=seed))
        ]),
        "RF_balanced": Pipeline([
            ("scaler", "passthrough"),
            ("model", RandomForestClassifier(n_estimators=100, max_depth=10, class_weight="balanced", random_state=seed))
        ])
    }

# ---------------- CV ----------------
def run_cv(models, X, y, folds, seed, logger):
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    results = []

    for name, model in models.items():
        logger.info(f"Training {name}")

        acc, prec, rec, f1, pr = [], [], [], [], []

        for tr, val in skf.split(X, y):
            model.fit(X.iloc[tr], y.iloc[tr])

            pred = model.predict(X.iloc[val])
            proba = model.predict_proba(X.iloc[val])[:, 1]

            acc.append(accuracy_score(y.iloc[val], pred))
            prec.append(precision_score(y.iloc[val], pred, zero_division=0))
            rec.append(recall_score(y.iloc[val], pred, zero_division=0))
            f1.append(f1_score(y.iloc[val], pred, zero_division=0))
            pr.append(average_precision_score(y.iloc[val], proba))

        results.append({
            "model": name,
            "accuracy": np.mean(acc),
            "precision": np.mean(prec),
            "recall": np.mean(rec),
            "f1": np.mean(f1),
            "pr_auc": np.mean(pr)
        })

    return pd.DataFrame(results)

# ---------------- SAVE ----------------
def save_all(results, models, X_test, y_test, out_dir, logger):
    os.makedirs(out_dir, exist_ok=True)

    results.to_csv(os.path.join(out_dir, "metrics.csv"), index=False)

    best = results.sort_values("pr_auc", ascending=False).iloc[0]["model"]
    dump(models[best], os.path.join(out_dir, "best_model.joblib"))

    logger.info(f"Saved results + best model ({best})")


def plot_pr_curves(models, X_test, y_test, out_dir):
    plt.figure()
    ax = plt.gca()

    for name, model in models.items():
        PrecisionRecallDisplay.from_estimator(
            model,
            X_test,
            y_test,
            ax=ax,
            name=name
        )

    plt.title("Precision-Recall Curves")
    plt.tight_layout()

    path = os.path.join(out_dir, "pr_curves.png")
    plt.savefig(path)
    plt.close()


def plot_calibration(models, X_test, y_test, out_dir):
    plt.figure()
    ax = plt.gca()

    for name, model in models.items():
        CalibrationDisplay.from_estimator(
            model,
            X_test,
            y_test,
            ax=ax,
            name=name
        )

    plt.title("Calibration Curves")
    plt.tight_layout()

    path = os.path.join(out_dir, "calibration.png")
    plt.savefig(path)
    plt.close()


# ---------------- MAIN ----------------
def main():
    # 1. Setup Parser First
    parser = argparse.ArgumentParser(description="Model Comparison CLI")
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--output-dir", default="./output")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    
    # Now parse args
    args = parser.parse_args()
    
    # 2. Setup Logging
    logger = setup_logging()
    logger.info("Starting pipeline")

    # 3. Create Directory
    os.makedirs(args.output_dir, exist_ok=True)

    # 4. Load & Validate
    df = load_data(args.data_path, logger)
    validate_data(df, logger)

    if args.dry_run:
        logger.info("DRY RUN MODE: Configuration validation only.")
        return

    # 5. Execute Pipeline
    X_train, X_test, y_train, y_test = split_data(df, args.random_seed)
    models = define_models(args.random_seed)
    results = run_cv(models, X_train, y_train, args.n_folds, args.random_seed, logger)

    # Fit models for plotting/saving
    for name, model in models.items():
        model.fit(X_train, y_train)

   # 6. Save & Plot
    save_all(results, models, X_test, y_test, args.output_dir, logger)

    # Filter for Top 3 models by PR-AUC to keep plots clean
    logger.info("Identifying top 3 models for visualization...")
    top_3_names = results.sort_values("pr_auc", ascending=False).head(3)["model"].tolist()
    top_3_models = {name: models[name] for name in top_3_names}

    # Plot only the top performers
    plot_pr_curves(top_3_models, X_test, y_test, args.output_dir)
    plot_calibration(top_3_models, X_test, y_test, args.output_dir)

    logger.info("Pipeline complete.")

if __name__ == "__main__":
    main()