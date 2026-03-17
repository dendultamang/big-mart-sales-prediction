"""Database storage module for MariaDB."""

import pandas as pd
from sqlalchemy import create_engine
import logging
import os

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def get_db_connection():
    user = os.getenv("MARIADB_USER", "user")
    password = os.getenv("MARIADB_PASSWORD", "password")
    host = os.getenv("MARIADB_HOST", "mariadb")
    port = os.getenv("MARIADB_PORT", "3306")
    db_name = os.getenv("MARIADB_DATABASE", "bigmart_sales")
    engine = create_engine(f"mysql+pymysql://{user}:{password}@{host}:{port}/{db_name}")
    return engine


def store_data(df: pd.DataFrame, table_name: str, if_exists: str = 'replace'):
    try:
        logger.info(f"Storing data to '{table_name}'...")
        engine = get_db_connection()
        df.to_sql(table_name, con=engine, if_exists=if_exists, index=False)
        logger.info("Stored successfully.")
    except Exception as e:
        logger.error(f"Failed to store: {e}")
        raise
