"""Load IEEE-CIS transactions and split them by time."""
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "isFraud"
TIME = "TransactionDT"  # seconds from an undisclosed reference date

# The 339 anonymous V columns are left out: they use most of the memory and
# cannot be explained to anyone reviewing a decision.
CATEGORICAL = ["ProductCD", "card4", "card6", "DeviceType"] + [f"M{i}" for i in range(1, 10)]
HIGH_CARDINALITY = [
    "card1", "card2", "card3", "card5", "addr1", "addr2",
    "P_emaildomain", "R_emaildomain", "DeviceInfo",
]
NUMERIC = (
    ["TransactionAmt", "dist1", "dist2"]
    + [f"C{i}" for i in range(1, 15)]
    + [f"D{i}" for i in range(1, 16)]
)
RAW_FEATURES = [TIME] + NUMERIC + CATEGORICAL + HIGH_CARDINALITY
IDENTITY = ["DeviceType", "DeviceInfo"]


def load(data_dir="data") -> pd.DataFrame:
    """Read the labelled files. Kaggle's test files have no labels, so we don't use them."""
    data_dir = Path(data_dir)
    cols = ["TransactionID", TARGET] + [c for c in RAW_FEATURES if c not in IDENTITY]
    dtypes = {c: "float32" for c in NUMERIC}
    tx = pd.read_csv(data_dir / "train_transaction.csv", usecols=cols, dtype=dtypes)
    identity = pd.read_csv(
        data_dir / "train_identity.csv", usecols=["TransactionID"] + IDENTITY
    )
    return tx.merge(identity, on="TransactionID", how="left", validate="one_to_one")


def time_split(df: pd.DataFrame, train=0.70, val=0.15):
    """Oldest rows train, the next tune, the newest test.

    A random split would let the model train on the future and overstate results.
    """
    df = df.sort_values(TIME, kind="stable").reset_index(drop=True)
    t1, t2 = np.quantile(df[TIME], [train, train + val])
    # Cut on time values so equal timestamps never land on both sides.
    return (
        df[df[TIME] <= t1],
        df[(df[TIME] > t1) & (df[TIME] <= t2)],
        df[df[TIME] > t2],
    )
