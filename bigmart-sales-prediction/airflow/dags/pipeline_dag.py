"""Big Mart Sales Prediction Pipeline DAG

FIX: run_eda moved AFTER preprocess_data so EDA reads the fully-encoded
processed feature matrix (all 12+ features) instead of the raw staging CSV.

New task order:
    ingest_data → preprocess_data → run_eda → train_models → health_check
"""

from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator
import sys
import os

sys.path.insert(0, '/opt/airflow')

default_args = {
    'owner': 'airflow',
    'depends_on_past': False,
    'start_date': datetime(2024, 1, 1),
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}


def setup_env():
    """Set env vars so source modules use correct paths inside Airflow container."""
    os.environ['DATA_PATH']      = '/opt/airflow/data'
    os.environ['STAGING_PATH']   = '/opt/airflow/data/staging'
    os.environ['PROCESSED_PATH'] = '/opt/airflow/data/processed'
    os.environ['ARTIFACTS_PATH'] = '/opt/airflow/artifacts'
    os.environ['MODELS_PATH']    = '/opt/airflow/artifacts/models'
    os.environ['EDA_OUTPUT_DIR'] = '/opt/airflow/artifacts/eda'
    os.environ['REPORTS_PATH']   = '/opt/airflow/artifacts/reports'


def run_ingestion(**kwargs):
    setup_env()
    from src.ingest import ingest_data
    result = ingest_data(
        source_path='/opt/airflow/data/train.csv',
        raw_path='/opt/airflow/data/raw',
        staging_path='/opt/airflow/data/staging'
    )
    kwargs['ti'].xcom_push(key='ingest_result', value=str(result))
    return "Ingestion complete"


def run_preprocessing(**kwargs):
    setup_env()
    from src.preprocess import run_preprocessing as preprocess
    result = preprocess()
    kwargs['ti'].xcom_push(key='preprocessing_result', value=str(result))
    return "Preprocessing complete"


def run_eda_task(**kwargs):
    """
    FIX: No longer passes data_path to raw staging CSV.
    eda.run_eda() will now automatically load X_train.csv + y_train.csv
    from PROCESSED_PATH — all 12+ encoded features will appear in plots.
    """
    setup_env()
    from src.eda import run_eda
    result = run_eda(log_mlflow=True)   # ← removed data_path='/opt/airflow/data/staging/train.csv'
    return f"EDA complete — {result.get('n_features', '?')} features in plots"


def run_training(**kwargs):
    setup_env()
    from src.train import train_all_models
    results = train_all_models(n_trials=3)
    kwargs['ti'].xcom_push(key='training_results', value=str(results))
    return "Training complete"


def run_health_check(**kwargs):
    import requests
    try:
        response = requests.get("http://api:8000/health", timeout=10)
        if response.status_code == 200:
            return "API health check passed"
        return f"API health check failed: {response.status_code}"
    except Exception as e:
        return f"API health check error: {e}"


with DAG(
    'bigmart_sales_prediction_pipeline',
    default_args=default_args,
    description='End-to-end Big Mart sales prediction MLOps pipeline',
    schedule_interval='@weekly',
    catchup=False,
    tags=['bigmart', 'mlops', 'pipeline'],
) as dag:

    ingest       = PythonOperator(task_id='ingest_data',     python_callable=run_ingestion)
    preprocess   = PythonOperator(task_id='preprocess_data', python_callable=run_preprocessing)
    eda          = PythonOperator(task_id='run_eda',         python_callable=run_eda_task)
    train        = PythonOperator(task_id='train_models',    python_callable=run_training)
    health_check = PythonOperator(task_id='health_check',    python_callable=run_health_check)

    ingest >> preprocess >> eda >> train >> health_check
