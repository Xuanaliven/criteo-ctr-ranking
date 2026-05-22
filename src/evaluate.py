"""
Evaluation utilities: AUC-ROC, Log-loss, and feature importance.

All public functions accept plain numpy arrays or pandas Series.
"""
import logging
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")  # headless backend, safe for script usage
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

logger = logging.getLogger(__name__)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    prefix: str = "",
) -> Dict[str, float]:
    """
    Compute AUC and Log-loss.

    Parameters
    ----------
    y_true : array-like of int   (0 / 1)
    y_pred : array-like of float (predicted probabilities)
    prefix : str
        Optional prefix prepended to metric names (e.g. "val_").

    Returns
    -------
    dict with keys  "<prefix>auc"  and  "<prefix>logloss"
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    auc     = roc_auc_score(y_true, y_pred)
    logloss = log_loss(y_true, y_pred)

    metrics = {
        f"{prefix}auc":     round(auc,     6),
        f"{prefix}logloss": round(logloss, 6),
    }
    return metrics


def print_metrics(metrics: Dict[str, float], title: str = "") -> None:
    """Pretty-print a metrics dict."""
    header = f"  {title}  " if title else ""
    bar    = "-" * max(40, len(header) + 4)
    print(bar)
    if header:
        print(header)
        print(bar)
    for k, v in metrics.items():
        print(f"  {k:<20s}: {v:.6f}")
    print(bar)


def save_metrics_csv(
    metrics: Dict[str, float],
    filepath,
    model_name: str = "",
) -> None:
    """
    Append (or create) a CSV row with the evaluation metrics.

    Parameters
    ----------
    metrics   : dict returned by compute_metrics()
    filepath  : path-like to the output CSV
    model_name: optional label column value
    """
    row = {"model": model_name, **metrics}
    df  = pd.DataFrame([row])

    filepath = pd.io.common.stringify_path(filepath)
    try:
        existing = pd.read_csv(filepath)
        df = pd.concat([existing, df], ignore_index=True)
    except FileNotFoundError:
        pass

    df.to_csv(filepath, index=False)
    logger.info("Metrics saved to %s", filepath)


def plot_feature_importance(
    model,
    feature_names: List[str],
    top_n: int = 15,
    fig_path: Optional[Path] = None,
    csv_path: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Plot and save a horizontal bar chart of LightGBM feature importances.

    Parameters
    ----------
    model        : trained LGBMClassifier / LGBMModel
    feature_names: list of feature names matching the training matrix columns
    top_n        : number of top features to show (default 15)
    fig_path     : where to save the PNG (default: outputs/figures/feature_importance.png)
    csv_path     : where to save the CSV (default: outputs/tables/feature_importance.csv)

    Returns
    -------
    pd.DataFrame with columns ["feature", "importance"] sorted descending
    """
    # Resolve default paths relative to project outputs/
    project_root = Path(__file__).resolve().parent.parent
    if fig_path is None:
        fig_path = project_root / "outputs" / "figures" / "feature_importance.png"
    if csv_path is None:
        csv_path = project_root / "outputs" / "tables" / "feature_importance.csv"

    fig_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    importances = model.feature_importances_
    df_imp = (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    # Save CSV
    df_imp.to_csv(csv_path, index=False)
    logger.info("Feature importance CSV saved to %s", csv_path)

    # Plot top-N
    top = df_imp.head(top_n).iloc[::-1]  # reverse for bottom-to-top display
    fig, ax = plt.subplots(figsize=(9, max(4, top_n * 0.45)))
    ax.barh(top["feature"], top["importance"], color="#4C72B0", edgecolor="white")
    ax.set_xlabel("Importance (split count)", fontsize=11)
    ax.set_title(f"LightGBM — Top {top_n} Feature Importances", fontsize=13, pad=12)
    ax.tick_params(axis="y", labelsize=9)
    plt.tight_layout()
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)
    logger.info("Feature importance plot saved to %s", fig_path)

    return df_imp
