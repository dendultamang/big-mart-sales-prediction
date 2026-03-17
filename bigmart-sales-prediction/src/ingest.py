"""
Data Ingestion Pipeline for Big Mart Sales Prediction

Validates schema, copies to raw/, promotes to staging/.
"""

import pandas as pd
import os
import shutil
import logging
from datetime import datetime

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_data(filepath: str) -> pd.DataFrame:
    """Load CSV data from filepath"""
    logger.info(f"Loading data from {filepath}")
    df = pd.read_csv(filepath)
    logger.info(f"Loaded {len(df)} records with {len(df.columns)} columns")
    return df


def validate_schema(df: pd.DataFrame) -> bool:
    """Validate data schema and quality"""
    expected_columns = [
        'Item_Identifier', 'Item_Weight', 'Item_Fat_Content', 'Item_Visibility',
        'Item_Type', 'Item_MRP', 'Outlet_Identifier', 'Outlet_Establishment_Year',
        'Outlet_Size', 'Outlet_Location_Type', 'Outlet_Type', 'Item_Outlet_Sales'
    ]
    
    # Check columns
    missing = set(expected_columns) - set(df.columns)
    if missing:
        logger.error(f"Missing columns: {missing}")
        return False
    
    # Check for nulls
    nulls = df[expected_columns].isnull().sum().sum()
    if nulls > 0:
        logger.warning(f"Found {nulls} null values")
    
    # Check value ranges
    if df['Item_MRP'].min() < 0:
        logger.warning("Item_MRP has negative values")
    
    if df['Item_Outlet_Sales'].min() < 0:
        logger.warning("Item_Outlet_Sales has negative values")
    
    if df['Item_Visibility'].min() < 0 or df['Item_Visibility'].max() > 1:
        logger.warning("Item_Visibility has values outside [0, 1] range")
    
    logger.info("Schema validation passed")
    return True


def copy_to_raw(df: pd.DataFrame, raw_path: str) -> str:
    """Copy data to raw data directory with timestamp"""
    os.makedirs(raw_path, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_file = os.path.join(raw_path, f'bigmart_{timestamp}.csv')
    df.to_csv(output_file, index=False)
    logger.info(f"Saved raw data to {output_file}")
    return output_file


def promote_to_staging(df: pd.DataFrame, staging_path: str) -> str:
    """Promote validated data to staging"""
    os.makedirs(staging_path, exist_ok=True)
    output_file = os.path.join(staging_path, 'train.csv')
    df.to_csv(output_file, index=False)
    logger.info(f"Promoted data to staging: {output_file}")
    return output_file


def ingest_data(source_path: str, raw_path: str, staging_path: str) -> dict:
    """
    Complete ingestion pipeline
    
    Args:
        source_path: Path to source CSV file
        raw_path: Directory for raw data storage
        staging_path: Directory for staging data
    
    Returns:
        dict with ingestion results
    """
    try:
        # Load data
        df = load_data(source_path)
        
        # Validate
        if not validate_schema(df):
            raise ValueError("Schema validation failed")
        
        # Copy to raw
        raw_file = copy_to_raw(df, raw_path)
        
        # Promote to staging
        staging_file = promote_to_staging(df, staging_path)
        
        result = {
            'status': 'success',
            'records': len(df),
            'raw_file': raw_file,
            'staging_file': staging_file,
            'timestamp': datetime.now().isoformat()
        }
        
        logger.info(f"Ingestion complete: {result}")
        return result
        
    except Exception as e:
        logger.error(f"Ingestion failed: {e}")
        raise


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='Ingest Big Mart sales data')
    parser.add_argument('--source', required=True, help='Source CSV file path')
    parser.add_argument('--raw', default='data/raw', help='Raw data directory')
    parser.add_argument('--staging', default='data/staging', help='Staging data directory')
    args = parser.parse_args()
    
    result = ingest_data(args.source, args.raw, args.staging)
    print(f"Ingestion result: {result}")
