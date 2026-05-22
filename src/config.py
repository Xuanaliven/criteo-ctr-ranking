"""
Global configuration for the Avazu CTR prediction pipeline.
"""
from pathlib import Path

# ---------------------------------------------------------------------------
# Project root (one level above src/)
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Data paths
# ---------------------------------------------------------------------------
DATA_RAW_DIR   = ROOT_DIR / "data" / "raw"
TRAIN_FILE     = DATA_RAW_DIR / "train.csv"

OUTPUTS_DIR    = ROOT_DIR / "outputs"
FIGURES_DIR    = OUTPUTS_DIR / "figures"
TABLES_DIR     = OUTPUTS_DIR / "tables"

# ---------------------------------------------------------------------------
# Avazu dataset schema
# Comma-separated, has header row.
#
# Full columns:
#   id, click, hour, C1, banner_pos, site_id, site_domain, site_category,
#   app_id, app_domain, app_category, device_id, device_ip, device_model,
#   device_type, device_conn_type, C14, C15, C16, C17, C18, C19, C20, C21
#
# Dropped at load time:
#   id   – row identifier, no signal
#   hour – timestamp; skip until time features are added
# ---------------------------------------------------------------------------
LABEL_COL = "click"

INT_COLS = [
    "C1", "banner_pos",
    "device_type", "device_conn_type",
    "C14", "C15", "C16", "C17", "C18", "C19", "C20", "C21",
]

CAT_COLS = [
    "site_id", "site_domain", "site_category",
    "app_id", "app_domain", "app_category",
    "device_id", "device_ip", "device_model",
]

DROP_COLS = ["id"]

ALL_COLS = [LABEL_COL] + INT_COLS + CAT_COLS   # columns kept after dropping

# ---------------------------------------------------------------------------
# Sampling / reproducibility
# ---------------------------------------------------------------------------
RANDOM_SEED  = 42
SAMPLE_NROWS = 1_000_000   # set to None to load the full dataset

# ---------------------------------------------------------------------------
# Train / validation split ratio
# ---------------------------------------------------------------------------
VAL_SIZE = 0.2

# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------
MIN_FREQ_THRESHOLD = 10

# ---------------------------------------------------------------------------
# LightGBM hyperparameters (baseline)
# ---------------------------------------------------------------------------
LGBM_PARAMS = {
    "objective":        "binary",
    "metric":           "binary_logloss",
    "learning_rate":    0.05,
    "num_leaves":       63,
    "max_depth":        -1,
    "min_child_samples": 20,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq":     1,
    "lambda_l2":        1.0,
    "n_estimators":     500,
    "early_stopping_rounds": 30,
    "verbose":          -1,
    "random_state":     RANDOM_SEED,
    "n_jobs":           -1,
}

# ---------------------------------------------------------------------------
# Logistic Regression hyperparameters (baseline)
# ---------------------------------------------------------------------------
LR_PARAMS = {
    "C":            0.1,
    "solver":       "lbfgs",
    "max_iter":     1000,
    "random_state": RANDOM_SEED,
    "n_jobs":       -1,
}
