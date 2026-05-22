"""
Feature engineering for the Avazu CTR pipeline.

Steps applied in order:
  1. Hour features    – parse YYMMDDHH into hour_of_day and day_of_week, drop raw hour.
  2. Numerical features  – fill missing with median, then log1p transform.
  3. Categorical features – frequency-encode with rare-value bucketing.
"""
import logging
from typing import List

import numpy as np
import pandas as pd

from config import CAT_COLS, INT_COLS, MIN_FREQ_THRESHOLD

logger = logging.getLogger(__name__)

# hour_of_day and day_of_week are added by HourTransformer and join INT_COLS
HOUR_FEATURES = ["hour_of_day", "day_of_week"]


# ---------------------------------------------------------------------------
# Hour features
# ---------------------------------------------------------------------------

class HourTransformer:
    """
    Parses the raw `hour` column (format YYMMDDHH, e.g. 14102100)
    into two cyclical-friendly integer features:
      - hour_of_day : 0-23
      - day_of_week : 0 (Mon) – 6 (Sun)
    Drops the original `hour` column afterwards.
    """

    def fit(self, df: pd.DataFrame) -> "HourTransformer":
        return self  # stateless

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if "hour" not in df.columns:
            return df
        df = df.copy()
        hour_str = df["hour"].astype(str).str.zfill(8)  # ensure 8 digits
        df["hour_of_day"] = hour_str.str[-2:].astype("float32")
        dates = pd.to_datetime(hour_str.str[:6], format="%y%m%d", errors="coerce")
        df["day_of_week"] = dates.dt.dayofweek.astype("float32")
        df.drop(columns=["hour"], inplace=True)
        logger.debug("HourTransformer: added hour_of_day, day_of_week; dropped hour.")
        return df

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)


# ---------------------------------------------------------------------------
# Numerical features
# ---------------------------------------------------------------------------

class NumericalTransformer:
    """Median imputation + log1p scaling for integer features."""

    def __init__(self, cols: List[str] = INT_COLS):
        self.cols = cols
        self.medians_: dict = {}

    def fit(self, df: pd.DataFrame) -> "NumericalTransformer":
        for col in self.cols:
            if col in df.columns:
                self.medians_[col] = df[col].median()
        logger.debug("NumericalTransformer fitted on %d columns.", len(self.medians_))
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for col, median in self.medians_.items():
            if col in df.columns:
                df[col] = df[col].fillna(median)
                df[col] = np.log1p(np.clip(df[col], a_min=0, a_max=None)).astype("float32")
        return df

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)


# ---------------------------------------------------------------------------
# Categorical features
# ---------------------------------------------------------------------------

_MISSING_TOKEN = "__MISSING__"


class FrequencyEncoder:
    """
    Encodes each categorical column as its frequency count observed in training.
    Rare categories (count < MIN_FREQ_THRESHOLD) are merged into one bucket.
    Unseen categories at inference time are also mapped to the rare bucket.
    """

    def __init__(
        self,
        cols: List[str] = CAT_COLS,
        min_freq: int = MIN_FREQ_THRESHOLD,
    ):
        self.cols = cols
        self.min_freq = min_freq
        self.freq_maps_: dict = {}
        self.rare_value_: dict = {}

    def fit(self, df: pd.DataFrame) -> "FrequencyEncoder":
        for col in self.cols:
            counts = df[col].fillna(_MISSING_TOKEN).value_counts()
            rare_mask = counts < self.min_freq
            self.freq_maps_[col]  = {v: int(c) for v, c in counts[~rare_mask].items()}
            self.rare_value_[col] = int(counts[rare_mask].sum())
        logger.debug("FrequencyEncoder fitted on %d columns.", len(self.cols))
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for col in self.cols:
            fm = self.freq_maps_.get(col, {})
            rv = self.rare_value_.get(col, 0)
            df[col] = (
                df[col]
                .fillna(_MISSING_TOKEN)
                .map(lambda v, fm=fm, rv=rv: fm.get(v, rv))
                .astype("float32")
            )
        return df

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)


# ---------------------------------------------------------------------------
# Combined pipeline
# ---------------------------------------------------------------------------

class CriteoFeaturePipeline:
    """
    Applies in order: HourTransformer → NumericalTransformer → FrequencyEncoder.

    Usage
    -----
    pipeline = CriteoFeaturePipeline()
    df_train = pipeline.fit_transform(df_train)
    df_val   = pipeline.transform(df_val)
    """

    def __init__(
        self,
        int_cols: List[str] = INT_COLS,
        cat_cols: List[str] = CAT_COLS,
        min_freq: int = MIN_FREQ_THRESHOLD,
    ):
        self.hour_transformer = HourTransformer()
        self.num_transformer  = NumericalTransformer(cols=int_cols)
        self.freq_encoder     = FrequencyEncoder(cols=cat_cols + HOUR_FEATURES, min_freq=min_freq)

    def fit(self, df: pd.DataFrame) -> "CriteoFeaturePipeline":
        df = self.hour_transformer.transform(df)   # stateless, no fit needed
        self.num_transformer.fit(df)
        self.freq_encoder.fit(df)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = self.hour_transformer.transform(df)
        df = self.num_transformer.transform(df)
        df = self.freq_encoder.transform(df)
        return df

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)

    @property
    def feature_cols(self) -> List[str]:
        return self.num_transformer.cols + self.freq_encoder.cols
