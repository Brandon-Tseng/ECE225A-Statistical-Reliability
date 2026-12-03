"""Baseline pipeline inherited from ECE 285; evaluation retains counts."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

from .preprocessing import AGE_GROUPS


def prepare_features(df):
    """Separate features, outcomes and evaluation groups; retain age."""
    y = df["y"]
    age_group = df["age_group"]
    X = df.drop(columns=["y", "age_group"])
    return X, y, age_group

def build_model(X):
    """Build the preprocessing and logistic regression pipeline."""

    numeric_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                StandardScaler(),
                numeric_features
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            )
        ]
    )

    model = Pipeline([
        ("preprocessor", preprocessor),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                random_state=42
            )
        )
    ])

    return model

def evaluate_model(y_true, y_pred, age_group):
    """Retain all four confusion counts for each predeclared age group."""
    y_true, y_pred, age_group = map(np.asarray, (y_true, y_pred, age_group))
    rows = []
    for group in AGE_GROUPS:
        mask = age_group == group
        if mask.any():
            tn, fp, fn, tp = confusion_matrix(y_true[mask], y_pred[mask], labels=[0, 1]).ravel()
        else:
            tn = fp = fn = tp = 0
        rows.append(dict(age_group=group, total_samples=int(mask.sum()),
                         actual_positives=int(tp + fn), actual_negatives=int(fp + tn),
                         TP=int(tp), FP=int(fp), TN=int(tn), FN=int(fn)))
    return pd.DataFrame(rows)

