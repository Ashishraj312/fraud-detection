"""Feature engineering. Anything learned from data is learned from training rows only."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CATEGORICAL, HIGH_CARDINALITY, NUMERIC, RAW_FEATURES, TIME

ENGINEERED = ["amt_log", "amt_cents", "hour", "n_missing"]
FREQUENCY = [f"{c}_freq" for c in HIGH_CARDINALITY]
NUMERIC_OUT = NUMERIC + ENGINEERED + FREQUENCY


def as_key(series: pd.Series) -> pd.Series:
    """Text form of an ID so that 150, 150.0 and "150" all match."""
    def one(v):
        if pd.isna(v):
            return "missing"
        if isinstance(v, (int, float, np.integer, np.floating)):
            return f"{float(v):g}" if abs(v) < 1e5 else str(int(v))
        return str(v)
    return series.astype(object).map(one)


class FeatureBuilder(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        # How common each card, address or email domain was in training.
        self.freq_ = {
            c: as_key(X[c]).value_counts(normalize=True).to_dict() for c in HIGH_CARDINALITY
        }
        return self

    def transform(self, X):
        X = X.reindex(columns=RAW_FEATURES)
        out = X[NUMERIC].apply(pd.to_numeric).astype("float32")
        amount = out["TransactionAmt"]
        out["amt_log"] = np.log1p(amount)
        out["amt_cents"] = (amount % 1).round(3)
        # Raw time is not a feature: the model would only memorise dates.
        out["hour"] = (X[TIME].astype("float64") // 3600 % 24).astype("float32")
        out["n_missing"] = X.isna().sum(axis=1).astype("float32")
        for c in HIGH_CARDINALITY:
            # Values never seen in training get 0, a signal in itself.
            out[f"{c}_freq"] = as_key(X[c]).map(self.freq_[c]).fillna(0).astype("float32")
        for c in CATEGORICAL:
            out[c] = X[c].astype(object).where(X[c].notna(), "missing").astype(str)
        return out


def _one_hot():
    return OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)


def linear_preprocessor():
    """Logistic regression needs filled gaps and comparable scales."""
    numeric = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
        StandardScaler(),
    )
    return ColumnTransformer([("num", numeric, NUMERIC_OUT), ("cat", _one_hot(), CATEGORICAL)])


def tree_preprocessor():
    """XGBoost handles missing values and scale by itself."""
    return ColumnTransformer(
        [("num", "passthrough", NUMERIC_OUT), ("cat", _one_hot(), CATEGORICAL)],
        verbose_feature_names_out=False,
    )
