"""Dataset loading and joint stratification adapted from ECE 285."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "bank-full.csv"
RANDOM_STATE = 42
AGE_GROUPS = ["Under 30", "30–49", "50+"]


def load_data(path=DATA_PATH):
    """Load the full original dataset; never silently discard rows."""
    df = pd.read_csv(path, sep=";")
    if len(df) != 45211 or "duration" not in df or "age" not in df:
        raise ValueError("Expected the 45,211-row bank-full.csv with age and duration.")
    if not df["y"].isin(["yes", "no"]).all() or df.isna().any().any():
        raise ValueError("Unexpected outcome or missing value; inspect the source data.")
    df["y"] = df["y"].map({"yes": 1, "no": 0})
    df["age_group"] = np.select(
        [df["age"] < 30, df["age"] < 50], AGE_GROUPS[:2], default="50+"
    )
    return df.drop(columns=["duration"])


def explore_data(df):
    """Return age-group counts and subscription rates for any split."""
    summary = df.groupby("age_group")["y"].agg(
        total_samples="count", positive_samples="sum", subscription_rate="mean"
    ).reindex(AGE_GROUPS)
    summary["negative_samples"] = summary["total_samples"] - summary["positive_samples"]
    return summary.reset_index()


def split_data(df):
    """One 70/30 split, jointly stratified by age group and outcome."""
    stratify_labels = df["age_group"] + "_" + df["y"].astype(str)
    train, test = train_test_split(
        df, test_size=0.30, random_state=RANDOM_STATE, stratify=stratify_labels
    )
    return train, test
