"""
Data Drift Detection using Kolmogorov-Smirnov test.
"""

import pandas as pd
import numpy as np
from scipy.stats import ks_2samp
import logging
import os
import json
from datetime import datetime
from typing import List

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

REPORTS_PATH = os.environ.get("REPORTS_PATH", os.path.join(os.environ.get("ARTIFACTS_PATH", "artifacts"), "reports"))


def ensure_directories():
    os.makedirs(REPORTS_PATH, exist_ok=True)


def detect_drift(reference_path: str, current_path: str, threshold: float = 0.05, features: List[str] = None) -> bool:
    logger.info("=" * 50)
    logger.info("Starting Data Drift Detection")
    logger.info("=" * 50)
    ensure_directories()

    ref_df = pd.read_csv(reference_path)
    curr_df = pd.read_csv(current_path)

    if features is None:
        features = [c for c in ref_df.columns if c in curr_df.columns and pd.api.types.is_numeric_dtype(ref_df[c])]

    drift_report = {
        'timestamp': datetime.now().isoformat(),
        'reference_samples': len(ref_df), 'current_samples': len(curr_df),
        'threshold': threshold, 'features': {}, 'drift_detected': False, 'drifted_features': []
    }

    for feat in features:
        if feat not in ref_df.columns or feat not in curr_df.columns:
            continue
        stat, pval = ks_2samp(ref_df[feat].dropna().values, curr_df[feat].dropna().values)
        is_drift = bool(pval < threshold)
        drift_report['features'][feat] = {'ks_statistic': float(stat), 'p_value': float(pval), 'drift_detected': is_drift}
        if is_drift:
            drift_report['drifted_features'].append(feat)
            logger.warning(f"DRIFT in '{feat}': p={pval:.6f}")

    drift_report['drift_detected'] = bool(len(drift_report['drifted_features']) > 0)
    report_path = os.path.join(REPORTS_PATH, f"drift_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    with open(report_path, 'w') as f:
        json.dump(drift_report, f, indent=2)

    if drift_report['drift_detected']:
        logger.warning(f"DRIFT DETECTED in {len(drift_report['drifted_features'])} features")
    else:
        logger.info("No significant drift detected")
    return drift_report['drift_detected']


def get_drift_summary(report_path: str = None) -> dict:
    if report_path is None:
        reports = [f for f in os.listdir(REPORTS_PATH) if f.startswith('drift_report_')]
        if not reports:
            return {'error': 'No drift reports found'}
        report_path = os.path.join(REPORTS_PATH, sorted(reports)[-1])
    with open(report_path, 'r') as f:
        report = json.load(f)
    return {'timestamp': report['timestamp'], 'drift_detected': report['drift_detected'],
            'drifted_features': report['drifted_features']}


if __name__ == "__main__":
    try:
        drift = detect_drift("data/processed/X_train.csv", "data/processed/X_test.csv")
        print(f"Drift Detected: {drift}")
    except Exception as e:
        logger.error(f"Drift detection failed: {e}")
        exit(1)


def generate_drift_report(reference_path: str, current_path: str, output_dir: str = None, threshold: float = 0.05) -> dict:
    """Wrapper that returns the full drift report dict (used by monitoring DAG)."""
    global REPORTS_PATH
    if output_dir:
        REPORTS_PATH = output_dir
    ensure_directories()

    ref_df = pd.read_csv(reference_path)
    curr_df = pd.read_csv(current_path)
    features = [c for c in ref_df.columns if c in curr_df.columns and pd.api.types.is_numeric_dtype(ref_df[c])]

    drift_report = {
        'timestamp': datetime.now().isoformat(),
        'reference_samples': len(ref_df), 'current_samples': len(curr_df),
        'threshold': threshold, 'features': {}, 'drift_detected': False, 'drifted_features': []
    }

    for feat in features:
        stat, pval = ks_2samp(ref_df[feat].dropna().values, curr_df[feat].dropna().values)
        is_drift = bool(pval < threshold)
        drift_report['features'][feat] = {'ks_statistic': float(stat), 'p_value': float(pval), 'drift_detected': is_drift}
        if is_drift:
            drift_report['drifted_features'].append(feat)

    drift_report['drift_detected'] = bool(len(drift_report['drifted_features']) > 0)

    report_path = os.path.join(REPORTS_PATH, f"drift_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    with open(report_path, 'w') as f:
        json.dump(drift_report, f, indent=2)
    logger.info(f"Drift report saved: {report_path}")
    return drift_report
