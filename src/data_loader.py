"""
Data loading utilities for the Avazu CTR dataset.

The raw file is comma-separated with a header row:
  id, click, hour, C1, banner_pos, site_id, site_domain, site_category,
  app_id, app_domain, app_category, device_id, device_ip, device_model,
  device_type, device_conn_type, C14, C15, C16, C17, C18, C19, C20, C21
"""
import logging
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from config import CAT_COLS, DROP_COLS, INT_COLS, LABEL_COL, RANDOM_SEED, VAL_SIZE

logger = logging.getLogger(__name__)


def load_avazu(
    filepath: Path,
    nrows: Optional[int] = None,
    dtype_int: str = "float32",
) -> pd.DataFrame:
    """
    Read the Avazu CSV file into a DataFrame.

    Parameters
    ----------
    filepath : Path
        Path to train.csv.
    nrows : int, optional
        If given, only the first *nrows* rows are read (excluding header).
    dtype_int : str
        dtype for integer columns; float32 supports NaN and halves memory.

    Returns
    -------
    pd.DataFrame with columns: [LABEL_COL] + INT_COLS + CAT_COLS
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(
            f"Dataset not found at {filepath}.\n"
            "Place train.csv in data/raw/."
        )

    logger.info("Loading %s (nrows=%s) …", filepath.name, nrows or "all")

    df = pd.read_csv(
        filepath,
        sep=",",
        header=0,
        nrows=nrows,
        dtype={col: dtype_int for col in INT_COLS},
    )

    # Drop id and hour
    df.drop(columns=[c for c in DROP_COLS if c in df.columns], inplace=True)

    # label → uint8
    df[LABEL_COL] = df[LABEL_COL].astype("uint8")

    # categorical columns → object
    for col in CAT_COLS:
        if col in df.columns:
            df[col] = df[col].astype("object")

    logger.info(
        "Loaded %d rows × %d cols | positive rate: %.4f",
        len(df),
        df.shape[1],
        df[LABEL_COL].mean(),
    )
    return df


def split_train_val(
    df: pd.DataFrame,
    val_size: float = VAL_SIZE,
    random_state: int = RANDOM_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Stratified train / validation split.

    Returns
    -------
    (df_train, df_val)
    """
    df_train, df_val = train_test_split(
        df,
        test_size=val_size,
        random_state=random_state,
        stratify=df[LABEL_COL],
    )
    logger.info("Train: %d rows | Val: %d rows", len(df_train), len(df_val))
    return df_train.reset_index(drop=True), df_val.reset_index(drop=True)
