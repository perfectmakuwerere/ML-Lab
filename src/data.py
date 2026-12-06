import logging
from pathlib import Path

import pandas as pd
import pandera.pandas as pa          # pip install pandera
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]   # src/ -> repo root
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

TARGET = "Churn"
ID_COL = "customerID"
TEST_SIZE = 0.2
RANDOM_STATE = 42  
YES_NO = ["Yes", "No"]
NO_INTERNET = ["Yes", "No", "No internet service"]

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Raw data file not found at {path}. Please ensure the file exists.")
    data = pd.read_csv(path)
    logger.info("Loaded raw data from %s with shape %s", path, data.shape)
    return data


def clean(df:pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    converted = df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    print(converted.isna().sum()) 
    print(df.loc[converted.isna(), ["tenure", "TotalCharges"]])
    missing = df["TotalCharges"].isna()
    assert (df.loc[missing, "tenure"] == 0).all(), \
        "Found missing TotalCharges for a customer with tenure > 0"

    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
    logger.info("Filled %d blank TotalCharges (tenure == 0) with 0", missing.sum())
    df[TARGET] = df[TARGET].map({"Yes": 1, "No": 0})
    assert df[TARGET].notna().all(), "Unexpected value in Churn column"
    df[TARGET] = df[TARGET].astype(int)

    
    df["SeniorCitizen"] = df["SeniorCitizen"].map({1: "Yes", 0: "No"})

    
    df = df.set_index(ID_COL)

    return df

 

SCHEMA = pa.DataFrameSchema(
    {
        "gender": pa.Column(str, pa.Check.isin(["Male", "Female"])),
        "SeniorCitizen": pa.Column(str, pa.Check.isin(YES_NO)),
        "Partner": pa.Column(str, pa.Check.isin(YES_NO)),
        "Dependents": pa.Column(str, pa.Check.isin(YES_NO)),
        "tenure": pa.Column(int, pa.Check.ge(0)),
        "PhoneService": pa.Column(str, pa.Check.isin(YES_NO)),
        "MultipleLines": pa.Column(str, pa.Check.isin(["Yes", "No", "No phone service"])),
        "InternetService": pa.Column(str, pa.Check.isin(["DSL", "Fiber optic", "No"])),
        "OnlineSecurity": pa.Column(str, pa.Check.isin(NO_INTERNET)),
        "OnlineBackup": pa.Column(str, pa.Check.isin(NO_INTERNET)),
        "DeviceProtection": pa.Column(str, pa.Check.isin(NO_INTERNET)),
        "TechSupport": pa.Column(str, pa.Check.isin(NO_INTERNET)),
        "StreamingTV": pa.Column(str, pa.Check.isin(NO_INTERNET)),
        "StreamingMovies": pa.Column(str, pa.Check.isin(NO_INTERNET)),
        "Contract": pa.Column(str, pa.Check.isin(["Month-to-month", "One year", "Two year"])),
        "PaperlessBilling": pa.Column(str, pa.Check.isin(YES_NO)),
        "PaymentMethod": pa.Column(str, pa.Check.isin([
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)",
        ])),
        "MonthlyCharges": pa.Column(float, pa.Check.gt(0)),
        "TotalCharges": pa.Column(float, pa.Check.ge(0)),
        TARGET: pa.Column(int, pa.Check.isin([0, 1])),
    },
    checks=[
        # Anyone billed for at least a month must have paid about one month or more.
        # The 0.9 margin allows for plan and price changes over time.
        pa.Check(
            lambda d: (d["tenure"] == 0) | (d["TotalCharges"] >= d["MonthlyCharges"] * 0.9),
            error="TotalCharges too low for tenure",
        ),
    ],
    strict=True,  # fail if a column is missing or an unexpected one appears
)


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Check the cleaned data against SCHEMA; list every failure at once."""
    validated = SCHEMA.validate(df, lazy=True)
    logger.info("Schema validation passed")
    return validated


# ---------------------------------------------------------------------------
# 4. Split
# ---------------------------------------------------------------------------
def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified train/test split. The test set stays locked until Stage 5."""
    train, test = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df[TARGET],  # keep the same churn rate in both sets
    )
    logger.info(
        "Train %s (churn %.3f) | Test %s (churn %.3f)",
        train.shape, train[TARGET].mean(), test.shape, test[TARGET].mean(),
    )
    return train, test


# ---------------------------------------------------------------------------
# 5. Save
# ---------------------------------------------------------------------------
def save(train: pd.DataFrame, test: pd.DataFrame, out_dir: Path = PROCESSED_DIR) -> None:
    """Write the splits to Parquet (keeps dtypes, unlike CSV)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    train.to_parquet(out_dir / "train.parquet")
    test.to_parquet(out_dir / "test.parquet")
    logger.info("Saved train and test to %s", out_dir)


# ---------------------------------------------------------------------------
# Run the whole pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    df = load_raw()
    df = clean(df)
    df = validate(df)
    train, test = split(df)
    save(train, test)
    logger.info("Stage 1 complete.")


if __name__ == "__main__":
    main()

















