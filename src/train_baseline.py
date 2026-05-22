"""
Baseline model training: Logistic Regression and LightGBM.

Run from the project root:
    python src/train_baseline.py

Optional CLI flags:
    --nrows   INT   number of rows to sample (default: from config.SAMPLE_NROWS)
    --model   STR   "lr" | "lgbm" | "all"  (default: "all")
"""
import argparse
import logging
import sys
from pathlib import Path

# Allow imports from src/ when running as a script
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import lightgbm as lgb

from config import (
    LABEL_COL,
    LGBM_PARAMS,
    LR_PARAMS,
    RANDOM_SEED,
    SAMPLE_NROWS,
    TABLES_DIR,
    TRAIN_FILE,
)
from data_loader import load_avazu, split_train_val
from evaluate import compute_metrics, plot_feature_importance, print_metrics, save_metrics_csv
from features import CriteoFeaturePipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_Xy(df: pd.DataFrame, feature_cols):
    X = df[feature_cols].values.astype("float32")
    y = df[LABEL_COL].values
    return X, y


# ---------------------------------------------------------------------------
# Logistic Regression
# ---------------------------------------------------------------------------

def train_lr(X_train, y_train, X_val, y_val) -> dict:
    logger.info("Training Logistic Regression …")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)

    model = LogisticRegression(**LR_PARAMS)
    model.fit(X_train, y_train)

    y_pred_val = model.predict_proba(X_val)[:, 1]
    metrics = compute_metrics(y_val, y_pred_val, prefix="val_")
    print_metrics(metrics, title="Logistic Regression — Validation")
    return metrics


# ---------------------------------------------------------------------------
# LightGBM
# ---------------------------------------------------------------------------

def train_lgbm(X_train, y_train, X_val, y_val, feature_names=None) -> dict:
    logger.info("Training LightGBM …")

    # Separate early_stopping_rounds from constructor params
    params = {k: v for k, v in LGBM_PARAMS.items() if k != "early_stopping_rounds"}
    early_stopping_rounds = LGBM_PARAMS.get("early_stopping_rounds", 30)

    model = lgb.LGBMClassifier(**params)
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[
            lgb.early_stopping(early_stopping_rounds, verbose=False),
            lgb.log_evaluation(period=50),
        ],
    )

    y_pred_val = model.predict_proba(X_val)[:, 1]
    metrics = compute_metrics(y_val, y_pred_val, prefix="val_")
    print_metrics(metrics, title="LightGBM — Validation")

    if feature_names is not None:
        plot_feature_importance(model, feature_names)

    return metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Train CTR baseline models.")
    parser.add_argument(
        "--nrows",
        type=int,
        default=SAMPLE_NROWS,
        help="Number of rows to load (default: config.SAMPLE_NROWS).",
    )
    parser.add_argument(
        "--model",
        choices=["lr", "lgbm", "all"],
        default="all",
        help="Which model(s) to train.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # 1. Load data
    df = load_avazu(TRAIN_FILE, nrows=args.nrows)
    df_train, df_val = split_train_val(df)

    # 2. Feature engineering (fit only on train split)
    pipeline = CriteoFeaturePipeline()
    df_train = pipeline.fit_transform(df_train)
    df_val   = pipeline.transform(df_val)

    feature_cols = pipeline.feature_cols
    X_train, y_train = _get_Xy(df_train, feature_cols)
    X_val,   y_val   = _get_Xy(df_val,   feature_cols)

    logger.info(
        "Feature matrix: train=%s  val=%s  features=%d",
        X_train.shape,
        X_val.shape,
        len(feature_cols),
    )

    # 3. Train models
    results = {}
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = TABLES_DIR / "baseline_metrics.csv"

    if args.model in ("lr", "all"):
        m = train_lr(X_train, y_train, X_val, y_val)
        results["lr"] = m
        save_metrics_csv(m, metrics_path, model_name="LogisticRegression")

    if args.model in ("lgbm", "all"):
        m = train_lgbm(X_train, y_train, X_val, y_val, feature_names=feature_cols)
        results["lgbm"] = m
        save_metrics_csv(m, metrics_path, model_name="LightGBM")

    # 4. Summary
    print("\n=== Summary ===")
    for name, m in results.items():
        print(f"  {name:<8s}  AUC={m['val_auc']:.4f}  Logloss={m['val_logloss']:.4f}")

    logger.info("All results saved to %s", metrics_path)


if __name__ == "__main__":
    main()
