"""
Data Preprocessing Pipeline for Big Mart Sales Prediction

Implements: missing value imputation, categorical encoding, feature engineering,
StandardScaler, train/val/test split (70/15/15).
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from scipy import stats
import logging
import joblib
import os

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

_base = os.environ.get("DATA_PATH", "data")
STAGING_PATH = os.environ.get("STAGING_PATH", os.path.join(_base, "staging"))
PROCESSED_PATH = os.environ.get("PROCESSED_PATH", os.path.join(_base, "processed"))
ARTIFACTS_PATH = os.environ.get("ARTIFACTS_PATH", "artifacts")


def ensure_directories():
    for path in [PROCESSED_PATH, ARTIFACTS_PATH]:
        os.makedirs(path, exist_ok=True)


def load_staging_data(filename: str = "train.csv") -> pd.DataFrame:
    file_path = os.path.join(STAGING_PATH, filename)
    if not os.path.exists(file_path):
        file_path = os.path.join(_base, "train.csv")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Data not found: {file_path}")
    logger.info(f"Loading from {file_path}")
    df = pd.read_csv(file_path)
    logger.info(f"Loaded {len(df)} rows")
    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Handle missing values in the Big Mart dataset"""
    logger.info("Handling missing values...")
    df = df.copy()
    # Fill missing Item_Weight with mean
    if 'Item_Weight' in df.columns:
        df['Item_Weight'].fillna(df['Item_Weight'].mean(), inplace=True)
    # Fill missing Outlet_Size with mode
    if 'Outlet_Size' in df.columns:
        df['Outlet_Size'].fillna(df['Outlet_Size'].mode()[0], inplace=True)
    logger.info(f"Missing values after imputation: {df.isnull().sum().sum()}")
    return df


def clean_categorical_values(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize categorical values"""
    logger.info("Cleaning categorical values...")
    df = df.copy()
    # Standardize Item_Fat_Content
    if 'Item_Fat_Content' in df.columns:
        df['Item_Fat_Content'] = df['Item_Fat_Content'].replace({
            'low fat': 'Low Fat', 'LF': 'Low Fat',
            'reg': 'Regular'
        })
    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Encode categorical columns using LabelEncoder"""
    logger.info("Encoding categorical features...")
    df = df.copy()
    categorical_cols = ['Item_Identifier', 'Item_Fat_Content', 'Item_Type',
                        'Outlet_Identifier', 'Outlet_Size', 'Outlet_Location_Type', 'Outlet_Type']
    label_encoders = {}
    for col in categorical_cols:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            label_encoders[col] = le
    # Save label encoders for inference
    joblib.dump(label_encoders, os.path.join(ARTIFACTS_PATH, "label_encoders.pkl"))
    logger.info(f"Encoded {len(label_encoders)} categorical columns")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer new features for Big Mart dataset"""
    logger.info("Engineering features...")
    df = df.copy()
    # Outlet Age
    if 'Outlet_Establishment_Year' in df.columns:
        current_year = 2026
        df['Outlet_Age'] = current_year - df['Outlet_Establishment_Year']
        df.drop(columns=['Outlet_Establishment_Year'], inplace=True)
    # Price per unit visibility
    if 'Item_MRP' in df.columns and 'Item_Visibility' in df.columns:
        df['Price_Per_Unit_Visibility'] = df['Item_MRP'] * df['Item_Visibility']
    logger.info(f"Features after engineering: {len(df.columns)}")
    return df


def handle_outliers_zscore(df: pd.DataFrame, threshold: float = 3.0) -> pd.DataFrame:
    logger.info(f"Handling outliers (Z-score threshold={threshold})...")
    original_len = len(df)
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    z_scores = np.abs(stats.zscore(df[numeric_cols]))
    mask = (z_scores < threshold).all(axis=1)
    df_clean = df[mask].reset_index(drop=True)
    removed = original_len - len(df_clean)
    logger.info(f"Removed {removed} outliers ({removed/original_len*100:.2f}%). Remaining: {len(df_clean)}")
    return df_clean


def scale_features(X: pd.DataFrame, fit: bool = True, scaler_path: str = None) -> tuple:
    logger.info("Scaling features with StandardScaler...")
    if fit:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        scaler_save_path = os.path.join(ARTIFACTS_PATH, "scaler.pkl")
        joblib.dump(scaler, scaler_save_path)
        logger.info(f"Scaler saved to {scaler_save_path}")
    else:
        if scaler_path is None:
            scaler_path = os.path.join(ARTIFACTS_PATH, "scaler.pkl")
        scaler = joblib.load(scaler_path)
        X_scaled = scaler.transform(X)
    return pd.DataFrame(X_scaled, columns=X.columns), scaler


def split_data(X: pd.DataFrame, y: pd.Series) -> tuple:
    logger.info("Splitting data (70/15/15)...")
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)
    logger.info(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    return X_train, y_train, X_val, y_val, X_test, y_test


def save_processed_data(X_train, y_train, X_val, y_val, X_test, y_test):
    ensure_directories()
    X_train.to_csv(os.path.join(PROCESSED_PATH, "X_train.csv"), index=False)
    pd.DataFrame(y_train).to_csv(os.path.join(PROCESSED_PATH, "y_train.csv"), index=False)
    X_val.to_csv(os.path.join(PROCESSED_PATH, "X_val.csv"), index=False)
    pd.DataFrame(y_val).to_csv(os.path.join(PROCESSED_PATH, "y_val.csv"), index=False)
    X_test.to_csv(os.path.join(PROCESSED_PATH, "X_test.csv"), index=False)
    pd.DataFrame(y_test).to_csv(os.path.join(PROCESSED_PATH, "y_test.csv"), index=False)
    joblib.dump(list(X_train.columns), os.path.join(ARTIFACTS_PATH, "feature_list.pkl"))
    logger.info("Processed data saved")


def run_preprocessing(target_col: str = 'Item_Outlet_Sales') -> dict:
    logger.info("=" * 50)
    logger.info("Starting Preprocessing Pipeline")
    logger.info("=" * 50)
    ensure_directories()
    df = load_staging_data()
    df = handle_missing_values(df)
    df = clean_categorical_values(df)
    df = encode_categoricals(df)
    df_eng = engineer_features(df)
    if target_col not in df_eng.columns:
        raise ValueError(f"Target column '{target_col}' not found")
    X = df_eng.drop(columns=[target_col])
    y = df_eng[target_col]
    df_clean = handle_outliers_zscore(pd.concat([X, y], axis=1))
    X = df_clean.drop(columns=[target_col])
    y = df_clean[target_col]
    X_scaled, _ = scale_features(X, fit=True)
    X_train, y_train, X_val, y_val, X_test, y_test = split_data(X_scaled, y)
    save_processed_data(X_train, y_train, X_val, y_val, X_test, y_test)
    logger.info("Preprocessing Completed!")
    return {'n_features': len(X_train.columns), 'train_size': len(X_train),
            'val_size': len(X_val), 'test_size': len(X_test), 'features': list(X_train.columns)}


if __name__ == "__main__":
    try:
        r = run_preprocessing()
        print(f"\nFeatures: {r['n_features']}, Train: {r['train_size']}, Val: {r['val_size']}, Test: {r['test_size']}")
    except Exception as e:
        logger.error(f"Preprocessing failed: {e}")
        exit(1)
