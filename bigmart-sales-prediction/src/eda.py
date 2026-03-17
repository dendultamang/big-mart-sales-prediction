"""
EDA Script for Big Mart Sales Prediction

Generates: descriptive statistics, correlation matrices, histograms,
boxplots, feature importance analysis. Outputs saved as artifacts.

FIXED: Now runs on processed (fully encoded) data so all 12+ features
appear in plots instead of only the 5 raw numeric columns.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
import mlflow
import os
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

EDA_OUTPUT_DIR = os.environ.get("EDA_OUTPUT_DIR", os.path.join(os.environ.get("ARTIFACTS_PATH", "artifacts"), "eda"))

# ── paths to processed splits (written by preprocess.py) ──────────────────────
_base        = os.environ.get("DATA_PATH", "data")
PROCESSED_PATH = os.environ.get("PROCESSED_PATH", os.path.join(_base, "processed"))
STAGING_PATH   = os.environ.get("STAGING_PATH",  os.path.join(_base, "staging"))


def ensure_output_dir():
    os.makedirs(EDA_OUTPUT_DIR, exist_ok=True)


# ── data loader ────────────────────────────────────────────────────────────────

def load_data(processed_path: str, staging_path: str) -> pd.DataFrame:
    """
    FIX: Load the fully-processed feature matrix (X_train + y_train) so that
    all encoded categoricals and engineered features are present as numeric
    columns.  Falls back to raw staging CSV only when processed files don't
    exist yet (shouldn't normally happen in the new DAG order).
    """
    x_path = os.path.join(processed_path, "X_train.csv")
    y_path = os.path.join(processed_path, "y_train.csv")

    if os.path.exists(x_path) and os.path.exists(y_path):
        logger.info(f"Loading processed data from {processed_path}")
        X = pd.read_csv(x_path)
        y = pd.read_csv(y_path).squeeze()          # Series
        df = X.copy()
        df['Item_Outlet_Sales'] = y.values
        logger.info(f"Loaded {len(df)} rows, {len(df.columns)} columns (all numeric)")
        return df

    # fallback – raw staging (will only give 5 numeric cols — expected)
    fallback = os.path.join(staging_path, "train.csv")
    if not os.path.exists(fallback):
        fallback = os.path.join(_base, "train.csv")
    logger.warning(
        f"Processed data not found — falling back to raw staging CSV: {fallback}. "
        "Only numeric columns will appear in plots."
    )
    df = pd.read_csv(fallback)
    logger.info(f"Loaded {len(df)} rows, {len(df.columns)} columns")
    return df


# ── plot helpers ───────────────────────────────────────────────────────────────

def generate_descriptive_statistics(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("Generating descriptive statistics...")
    stats = df.describe().T
    stats['missing']     = df.isnull().sum()
    stats['missing_pct'] = (df.isnull().sum() / len(df) * 100).round(2)
    stats.to_csv(os.path.join(EDA_OUTPUT_DIR, "descriptive_statistics.csv"))
    return stats


def generate_correlation_matrix(df: pd.DataFrame):
    logger.info("Generating correlation matrix...")
    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr()
    corr.to_csv(os.path.join(EDA_OUTPUT_DIR, "correlation_matrix.csv"))

    # FIX: figure height scales with number of features so labels aren't squashed
    n = len(corr)
    fig_size = max(12, n * 0.85)
    plt.figure(figsize=(fig_size, fig_size * 0.85))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", annot_kws={"size": 8},
        cmap='RdBu_r', center=0, square=True, linewidths=0.5,
        cbar_kws={"shrink": 0.8}
    )
    plt.title('Feature Correlation Matrix', fontsize=16, fontweight='bold')
    plt.xticks(rotation=45, ha='right', fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_OUTPUT_DIR, "correlation_heatmap.png"), dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"Heatmap generated with {n} features")


def generate_histograms(df: pd.DataFrame):
    logger.info("Generating histograms...")
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    n_cols = 4
    n_rows = (len(numeric_cols) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 4 * n_rows))
    axes = axes.flatten()
    for idx, col in enumerate(numeric_cols):
        axes[idx].hist(df[col].dropna(), bins=30, edgecolor='black', alpha=0.7, color='steelblue')
        axes[idx].set_title(col, fontsize=9)
        axes[idx].tick_params(labelsize=7)
    for idx in range(len(numeric_cols), len(axes)):
        axes[idx].set_visible(False)
    plt.suptitle(f'Feature Distributions ({len(numeric_cols)} features)', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_OUTPUT_DIR, "histograms.png"), dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"Histograms generated for {len(numeric_cols)} features")


def generate_boxplots(df: pd.DataFrame):
    logger.info("Generating boxplots...")
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    n_cols = 4
    n_rows = (len(numeric_cols) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 4 * n_rows))
    axes = axes.flatten()
    for idx, col in enumerate(numeric_cols):
        sns.boxplot(data=df, y=col, ax=axes[idx], color='steelblue')
        axes[idx].set_title(col, fontsize=9)
        axes[idx].tick_params(labelsize=7)
    for idx in range(len(numeric_cols), len(axes)):
        axes[idx].set_visible(False)
    plt.suptitle(f'Feature Boxplots — Outlier Detection ({len(numeric_cols)} features)',
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_OUTPUT_DIR, "boxplots.png"), dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"Boxplots generated for {len(numeric_cols)} features")


def generate_feature_importance(df: pd.DataFrame, target_col: str = 'Item_Outlet_Sales') -> pd.DataFrame:
    logger.info("Calculating feature importance...")
    if target_col not in df.columns:
        logger.warning(f"Target column '{target_col}' not found — skipping feature importance")
        return None

    numeric_df = df.select_dtypes(include=[np.number])
    if target_col not in numeric_df.columns:
        logger.warning("Target not numeric — skipping feature importance")
        return None

    X = numeric_df.drop(columns=[target_col])
    y = numeric_df[target_col]

    # drop NaN rows
    mask = X.notna().all(axis=1) & y.notna()
    X, y = X[mask], y[mask]

    rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X, y)

    importance_df = pd.DataFrame({
        'feature': X.columns,
        'importance': rf.feature_importances_
    }).sort_values('importance', ascending=False)

    importance_df.to_csv(os.path.join(EDA_OUTPUT_DIR, "feature_importance.csv"), index=False)

    # FIX: figure height scales with feature count so bars aren't squashed
    fig_height = max(6, len(importance_df) * 0.45)
    plt.figure(figsize=(12, fig_height))
    sns.barplot(data=importance_df, x='importance', y='feature', palette='viridis')
    plt.title(f'Feature Importance — Random Forest ({len(importance_df)} features)',
              fontsize=14, fontweight='bold')
    plt.xlabel('Importance Score')
    plt.tight_layout()
    plt.savefig(os.path.join(EDA_OUTPUT_DIR, "feature_importance.png"), dpi=150, bbox_inches='tight')
    plt.close()
    logger.info(f"Feature importance generated for {len(importance_df)} features")
    return importance_df


def log_to_mlflow(artifacts_dir: str):
    try:
        mlflow.set_experiment("BigMart_Sales_Prediction_EDA")
        with mlflow.start_run(run_name="eda_analysis"):
            for f in os.listdir(artifacts_dir):
                fp = os.path.join(artifacts_dir, f)
                if os.path.isfile(fp):
                    mlflow.log_artifact(fp)
            mlflow.log_param("timestamp", datetime.now().isoformat())
    except Exception as e:
        logger.warning(f"MLflow logging failed: {e}")


# ── public entry-point ─────────────────────────────────────────────────────────

def run_eda(
    data_path: str = None,          # kept for backward-compat but ignored when processed data exists
    log_mlflow: bool = False,
    processed_path: str = None,
    staging_path: str = None,
) -> dict:
    """
    Run EDA.

    In the Airflow DAG call this as:
        run_eda(log_mlflow=True)

    It will automatically pick up processed data written by preprocess.py.
    The old `data_path` kwarg is still accepted (ignored if processed data
    is available) so existing callers don't break.
    """
    logger.info("=" * 50)
    logger.info("Starting Exploratory Data Analysis")
    logger.info("=" * 50)
    ensure_output_dir()

    _proc    = processed_path or PROCESSED_PATH
    _staging = staging_path  or STAGING_PATH

    df = load_data(_proc, _staging)

    stats      = generate_descriptive_statistics(df)
    generate_correlation_matrix(df)
    generate_histograms(df)
    generate_boxplots(df)
    importance = generate_feature_importance(df)

    if log_mlflow:
        log_to_mlflow(EDA_OUTPUT_DIR)

    n_features = len(df.select_dtypes(include=[np.number]).columns)
    logger.info(f"EDA Completed! Plots generated for {n_features} numeric features.")
    return {
        'statistics':       stats,
        'feature_importance': importance,
        'artifacts_dir':    EDA_OUTPUT_DIR,
        'n_features':       n_features,
    }


if __name__ == "__main__":
    try:
        results = run_eda(log_mlflow=False)
        if results['feature_importance'] is not None:
            print(f"\nTotal features in plots: {results['n_features']}")
            print("\nTop 5 Features:")
            print(results['feature_importance'].head())
    except Exception as e:
        logger.error(f"EDA failed: {e}")
        exit(1)
