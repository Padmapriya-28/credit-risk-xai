"""Data loading, cleaning, preprocessing, and train-test split utilities.

This module downloads the UCI Default of Credit Card Clients dataset if it is
not already available locally, cleans common issues in the raw file, and
prepares scaled train/test splits for model training and prediction.
"""

from __future__ import annotations

import logging
import shutil
import zipfile
from io import BytesIO
from pathlib import Path
from typing import Dict

import pandas as pd
import requests
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
RAW_DATA_FILENAME = "default_of_credit_card_clients.xls"
PROCESSED_DATA_FILENAME = "credit_risk_cleaned.csv"

FEATURE_COLUMNS = [
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6",
]

EXPECTED_COLUMNS = ["ID", *FEATURE_COLUMNS, "DEFAULT_PAYMENT_NEXT_MONTH"]
TARGET_COLUMN = "DEFAULT_PAYMENT_NEXT_MONTH"


def ensure_directories() -> None:
    """Create all folders required by the project."""

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def download_dataset(force_download: bool = False) -> Path:
    """Download and extract the UCI dataset if it is missing locally."""

    ensure_directories()
    raw_file_path = RAW_DIR / RAW_DATA_FILENAME
    if raw_file_path.exists() and raw_file_path.stat().st_size > 0 and not force_download:
        return raw_file_path

    try:
        LOGGER.info("Downloading UCI credit card dataset from %s", UCI_ZIP_URL)
        response = requests.get(UCI_ZIP_URL, timeout=90)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(
            "Unable to download the UCI dataset. "
            "Check your internet connection or place the Excel file manually in data/raw/."
        ) from exc

    try:
        with zipfile.ZipFile(BytesIO(response.content)) as archive:
            xls_members = [name for name in archive.namelist() if name.lower().endswith(".xls")]
            if not xls_members:
                raise RuntimeError("The dataset archive does not contain an Excel file.")

            member_name = xls_members[0]
            extracted_path = RAW_DIR / Path(member_name).name
            with archive.open(member_name) as source, open(extracted_path, "wb") as target:
                shutil.copyfileobj(source, target)
    except zipfile.BadZipFile as exc:
        raise RuntimeError("The downloaded dataset archive is invalid.") from exc

    if extracted_path != raw_file_path:
        shutil.move(str(extracted_path), str(raw_file_path))

    return raw_file_path


def load_raw_dataset(file_path: Path | None = None) -> pd.DataFrame:
    """Load the raw dataset from the Excel file into a DataFrame."""

    dataset_path = file_path or download_dataset()

    last_error: Exception | None = None
    for header in (1, 0):
        try:
            dataframe = pd.read_excel(dataset_path, header=header)
            if dataframe.shape[1] == len(EXPECTED_COLUMNS):
                dataframe.columns = EXPECTED_COLUMNS
                return dataframe
        except Exception as exc:  # pragma: no cover - used as a fallback
            last_error = exc

    try:
        dataframe = pd.read_excel(dataset_path, header=None)
        if dataframe.shape[1] != len(EXPECTED_COLUMNS):
            raise ValueError(
                f"Unexpected dataset shape: {dataframe.shape}. "
                f"Expected {len(EXPECTED_COLUMNS)} columns."
            )
        dataframe.columns = EXPECTED_COLUMNS
        return dataframe
    except Exception as exc:
        if last_error is not None:
            raise RuntimeError("Failed to read the dataset Excel file.") from last_error
        raise RuntimeError("Failed to read the dataset Excel file.") from exc


def clean_credit_data(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Clean and standardize the raw dataset."""

    cleaned = dataframe.copy()
    cleaned.columns = [column.strip() for column in cleaned.columns]

    missing_columns = set(EXPECTED_COLUMNS) - set(cleaned.columns)
    if missing_columns:
        raise ValueError(
            f"Missing expected columns: {sorted(missing_columns)}. "
            "Check whether the dataset was loaded correctly."
        )

    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    cleaned = cleaned[EXPECTED_COLUMNS].copy()

    numeric_columns = [column for column in cleaned.columns if column != "ID"]
    for column in numeric_columns:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    cleaned["EDUCATION"] = cleaned["EDUCATION"].where(
        cleaned["EDUCATION"].isin([1, 2, 3, 4]), 4
    )
    cleaned["MARRIAGE"] = cleaned["MARRIAGE"].where(cleaned["MARRIAGE"].isin([1, 2, 3]), 3)

    for column in numeric_columns:
        if cleaned[column].isna().any():
            cleaned[column] = cleaned[column].fillna(cleaned[column].median())

    cleaned = cleaned.drop(columns=["ID"])
    cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].astype(int)
    return cleaned


def save_cleaned_data(dataframe: pd.DataFrame, file_path: Path | None = None) -> Path:
    """Save the cleaned dataset to the processed folder."""

    ensure_directories()
    output_path = file_path or (PROCESSED_DIR / PROCESSED_DATA_FILENAME)
    dataframe.to_csv(output_path, index=False)
    return output_path


def split_and_scale_data(
    dataframe: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict[str, object]:
    """Split the cleaned data and fit a StandardScaler on the training set."""

    features = dataframe[FEATURE_COLUMNS]
    target = dataframe[TARGET_COLUMN]

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=random_state,
        stratify=target,
    )

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    return {
        "x_train": x_train,
        "x_test": x_test,
        "y_train": y_train,
        "y_test": y_test,
        "x_train_scaled": x_train_scaled,
        "x_test_scaled": x_test_scaled,
        "scaler": scaler,
        "feature_names": FEATURE_COLUMNS,
    }


def load_and_prepare_data(
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict[str, object]:
    """Load, clean, save, split, and scale the credit risk dataset."""

    raw_file = download_dataset()
    raw_data = load_raw_dataset(raw_file)
    cleaned_data = clean_credit_data(raw_data)
    save_cleaned_data(cleaned_data)
    prepared = split_and_scale_data(cleaned_data, test_size=test_size, random_state=random_state)
    prepared["cleaned_data"] = cleaned_data
    return prepared


def build_customer_frame(customer_data: Dict[str, float]) -> pd.DataFrame:
    """Create a one-row DataFrame in the exact feature order expected by the model."""

    missing_fields = [field for field in FEATURE_COLUMNS if field not in customer_data]
    if missing_fields:
        raise ValueError(f"Missing customer input fields: {missing_fields}")

    ordered_values = {feature: customer_data[feature] for feature in FEATURE_COLUMNS}
    return pd.DataFrame([ordered_values], columns=FEATURE_COLUMNS)


def coerce_feature_types(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Convert user-provided feature values to numeric types for prediction."""

    coerced = dataframe.copy()
    for column in FEATURE_COLUMNS:
        coerced[column] = pd.to_numeric(coerced[column], errors="coerce")
        if coerced[column].isna().any():
            raise ValueError(f"Feature '{column}' must be a valid number.")
    return coerced
