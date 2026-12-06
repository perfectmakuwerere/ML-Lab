import logging

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.data import PROCESSED_DIR, TARGET

logger = logging.getLogger(__name__)

SERVICE_COLS = [
    "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
]
# Columns where "No internet service" / "No phone service" just repeat
# what InternetService / PhoneService already say
REDUNDANT_NO = [
    "MultipleLines", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with engineered features added."""
    df = df.copy()
    for col in REDUNDANT_NO:
        df[col] = df[col].replace({"No internet service": "No", "No phone service": "No"})
    df["num_services"] = (df[SERVICE_COLS] == "Yes").sum(axis=1)
    df["avg_monthly_spend"] = np.where(
        df["tenure"] > 0,
        df["TotalCharges"] / df["tenure"].replace(0, 1),
        df["MonthlyCharges"],
    )
    df["charge_increase"] = df["MonthlyCharges"] - df["avg_monthly_spend"]
    df["is_new_customer"] = (df["tenure"] <= 6).astype(int)
    df["auto_pay"] = df["PaymentMethod"].str.contains("automatic").astype(int)
    df["m2m_fiber"] = (
        (df["Contract"] == "Month-to-month") & (df["InternetService"] == "Fiber optic")
    ).astype(int)

    # Has internet but neither security nor tech support
    df["no_protection"] = (
        (df["InternetService"] != "No")
        & (df["OnlineSecurity"] == "No")
        & (df["TechSupport"] == "No")
    ).astype(int)

    # TotalCharges is very skewed (a few customers paid a lot).
    # log1p = log(1 + x): squeezes large values, safe at 0.
    df["log_total_charges"] = np.log1p(df["TotalCharges"])
    df = df.drop(columns=["TotalCharges"])

    return df
NUMERIC_FEATURES = [
    "tenure", "MonthlyCharges", "log_total_charges",
    "num_services", "avg_monthly_spend", "charge_increase",
]
BINARY_FEATURES = ["is_new_customer", "auto_pay", "m2m_fiber", "no_protection"]
CATEGORICAL_FEATURES = [
    "gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService",
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]
def build_preprocessor() -> Pipeline:
    """Feature engineering + scaling + one-hot encoding, as one Pipeline."""
    column_transformer = ColumnTransformer(
        transformers=[
            # Numbers: rescale to mean 0, std 1 (matters for logistic regression)
            ("num", StandardScaler(), NUMERIC_FEATURES),
            # 0/1 flags: already numbers, pass through unchanged
            ("bin", "passthrough", BINARY_FEATURES),
            # Text categories -> 0/1 columns.
            # drop="if_binary": Yes/No becomes ONE column, not two.
            # handle_unknown="ignore": a category never seen in training
            # (e.g. a new contract type in the API) gives all zeros, not a crash.
            ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore",
                                  sparse_output=False), CATEGORICAL_FEATURES),
        ],
        remainder="drop",              # anything not listed above is dropped
        verbose_feature_names_out=False,
    )

    return Pipeline([
        ("add_features", FunctionTransformer(add_features)),
        ("columns", column_transformer),
    ]).set_output(transform="pandas")  # keep column names in the output


def split_X_y(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate features (X) from the target (y)."""
    return df.drop(columns=[TARGET]), df[TARGET]


# ---------------------------------------------------------------------------
# Quick check: fit on train only and look at the result
# ---------------------------------------------------------------------------
def main() -> None:
    train = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    X_train, y_train = split_X_y(train)

    preprocessor = build_preprocessor()
    X_ready = preprocessor.fit_transform(X_train)   # fit on TRAIN only

    logger.info("Input %s -> model-ready %s", X_train.shape, X_ready.shape)
    logger.info("Any missing values: %s", X_ready.isna().any().any())
    print("\nFeature columns:")
    for name in X_ready.columns:
        print("  ", name)


if __name__ == "__main__":
    main()