"""Big Mart Sales Prediction Monitoring DAG

FIXES applied:
1. Removed dead check_data_drift() function (was never used — dag used
   check_data_drift_simple() which has no branching logic).
2. Replaced check_data_drift_simple with a proper BranchPythonOperator
   so drift actually triggers retraining instead of just logging a string.
3. Fixed log_monitoring_results XCom pull — was pulling from task_id
   'drift_check' but the key was pushed by 'drift_check' ✓ and
   'check_model_performance' ✓ — those were correct, but the branch
   path meant check_model_performance could be skipped, causing XCom to
   return None. Fixed with trigger_rule=ALL_DONE on log_results.
4. Added EmptyOperator no_retraining so the branch always has two valid
   downstream paths and Airflow doesn't mark skipped tasks as failed.
5. Unused imports (BranchPythonOperator, json already used — kept)
   cleaned up.
"""

from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.empty import EmptyOperator
from airflow.utils.trigger_rule import TriggerRule
import sys
import os
import json

sys.path.insert(0, '/opt/airflow')

default_args = {
    'owner': 'airflow',
    'depends_on_past': False,
    'start_date': datetime(2024, 1, 1),
    'email_on_failure': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}


def setup_env():
    os.environ['DATA_PATH']      = '/opt/airflow/data'
    os.environ['STAGING_PATH']   = '/opt/airflow/data/staging'
    os.environ['PROCESSED_PATH'] = '/opt/airflow/data/processed'
    os.environ['ARTIFACTS_PATH'] = '/opt/airflow/artifacts'
    os.environ['MODELS_PATH']    = '/opt/airflow/artifacts/models'
    os.environ['EDA_OUTPUT_DIR'] = '/opt/airflow/artifacts/eda'
    os.environ['REPORTS_PATH']   = '/opt/airflow/artifacts/reports'


# ── Task 1: Drift check (BranchPythonOperator) ────────────────────────────────

def check_data_drift(**kwargs):
    """
    FIX: Now a proper branch function — returns a task_id string so
    BranchPythonOperator can route to either trigger_retraining or
    no_retraining. Old version returned human-readable strings which
    Airflow silently ignored, so retraining was never actually triggered.
    """
    setup_env()
    ref_path = '/opt/airflow/data/processed/X_train.csv'
    cur_path = '/opt/airflow/data/processed/X_test.csv'

    if not os.path.exists(ref_path) or not os.path.exists(cur_path):
        kwargs['ti'].xcom_push(
            key='drift_report',
            value=json.dumps({'drift_detected': False, 'error': 'No processed data yet'})
        )
        # no data → skip retraining, go straight to perf check
        return 'no_retraining'

    from src.monitor import generate_drift_report
    report = generate_drift_report(
        reference_path=ref_path,
        current_path=cur_path,
        output_dir='/opt/airflow/artifacts/reports'
    )
    kwargs['ti'].xcom_push(key='drift_report', value=json.dumps(report))

    # FIX: return task_id strings, not plain text
    if report and report.get('drift_detected', False):
        return 'trigger_retraining'
    return 'no_retraining'


# ── Task 2a: Retraining (only runs when drift detected) ───────────────────────

def trigger_retraining(**kwargs):
    setup_env()
    from src.train import train_all_models
    results = train_all_models(n_trials=3)
    kwargs['ti'].xcom_push(key='retrain_result', value=str(results))
    return "Retraining complete"


# ── Task 3: Model performance check ───────────────────────────────────────────

def check_model_performance(**kwargs):
    """
    Sends a sample prediction request to the FastAPI endpoint and checks
    the response. Runs regardless of whether retraining happened.
    """
    import requests
    test_data = {
        "Item_Weight": 12.0,
        "Item_Fat_Content": "Low Fat",
        "Item_Visibility": 0.02,
        "Item_Type": "Dairy",
        "Item_MRP": 150.0,
        "Outlet_Identifier": "OUT049",
        "Outlet_Establishment_Year": 1999,
        "Outlet_Size": "Medium",
        "Outlet_Location_Type": "Tier 1",
        "Outlet_Type": "Supermarket Type1"
    }
    try:
        response = requests.post("http://api:8000/predict", json=test_data, timeout=15)
        if response.status_code == 200:
            result = response.json()
            kwargs['ti'].xcom_push(key='perf_check', value=json.dumps(result))
            return "Performance check passed"
        return f"Performance check failed: {response.status_code}"
    except Exception as e:
        return f"Performance check error: {e}"


# ── Task 4: Log results ───────────────────────────────────────────────────────

def log_monitoring_results(**kwargs):
    ti = kwargs['ti']

    # FIX: task_ids corrected to match actual task_id strings defined in DAG
    drift_report = ti.xcom_pull(task_ids='drift_check', key='drift_report')
    perf_check   = ti.xcom_pull(task_ids='check_model_performance', key='perf_check')
    retrain      = ti.xcom_pull(task_ids='trigger_retraining', key='retrain_result')

    print("=" * 50)
    print("MONITORING SUMMARY")
    print("=" * 50)
    print(f"Drift report:       {drift_report}")
    print(f"Retraining result:  {retrain or 'Not triggered'}")
    print(f"Performance check:  {perf_check}")
    print("=" * 50)
    return "Monitoring results logged"


# ── DAG definition ────────────────────────────────────────────────────────────

with DAG(
    'bigmart_sales_prediction_monitoring',
    default_args=default_args,
    description='Monitor model performance and data drift',
    schedule_interval='@daily',
    catchup=False,
    tags=['bigmart', 'mlops', 'monitoring'],
) as dag:

    # Branch: routes to trigger_retraining OR no_retraining
    drift_check = BranchPythonOperator(   # FIX: was PythonOperator — branch had no effect
        task_id='drift_check',
        python_callable=check_data_drift,
    )

    # Path A: drift detected → retrain
    retrain = PythonOperator(
        task_id='trigger_retraining',
        python_callable=trigger_retraining,
    )

    # Path B: no drift → skip retraining
    # FIX: added this missing EmptyOperator so the branch has a valid "no" path
    no_retrain = EmptyOperator(task_id='no_retraining')

    # Always runs after branch resolves (either path)
    # FIX: trigger_rule=ALL_DONE so this runs even when one branch was skipped
    perf_check = PythonOperator(
        task_id='check_model_performance',
        python_callable=check_model_performance,
        trigger_rule=TriggerRule.ALL_DONE,
    )

    log_results = PythonOperator(
        task_id='log_results',
        python_callable=log_monitoring_results,
        trigger_rule=TriggerRule.ALL_DONE,  # FIX: runs even if retrain was skipped
    )

    # ── DAG flow ──────────────────────────────────────────────────────────────
    #
    #                    ┌─► trigger_retraining ─┐
    #   drift_check ────►│                        ├─► check_model_performance ─► log_results
    #                    └─► no_retraining ───────┘
    #
    drift_check >> [retrain, no_retrain] >> perf_check >> log_results
