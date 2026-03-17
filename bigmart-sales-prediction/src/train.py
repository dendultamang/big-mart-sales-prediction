"""
Model Training Pipeline for Big Mart Sales Prediction

Models: Random Forest, XGBoost, MLP
Hyperparameter optimization: Optuna, K-Fold CV
Metrics: R², RMSE, MAE. Tracked with MLflow.
"""

import pandas as pd
import numpy as np
import optuna
import mlflow
import mlflow.sklearn
import mlflow.xgboost
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
import xgboost as xgb
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import cross_val_score, KFold
import logging
import argparse
import os
import joblib
from datetime import datetime

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)

PROCESSED_PATH = os.environ.get("PROCESSED_PATH", os.path.join(os.environ.get("DATA_PATH", "data"), "processed"))
ARTIFACTS_PATH = os.environ.get("ARTIFACTS_PATH", "artifacts")
MODELS_PATH = os.environ.get("MODELS_PATH", os.path.join(ARTIFACTS_PATH, "models"))


def ensure_directories():
    for path in [ARTIFACTS_PATH, MODELS_PATH]:
        os.makedirs(path, exist_ok=True)


def load_processed_data() -> tuple:
    logger.info(f"Loading processed data from {PROCESSED_PATH}...")
    X_train = pd.read_csv(os.path.join(PROCESSED_PATH, "X_train.csv"))
    y_train = pd.read_csv(os.path.join(PROCESSED_PATH, "y_train.csv")).values.ravel()
    X_val = pd.read_csv(os.path.join(PROCESSED_PATH, "X_val.csv"))
    y_val = pd.read_csv(os.path.join(PROCESSED_PATH, "y_val.csv")).values.ravel()
    X_test = pd.read_csv(os.path.join(PROCESSED_PATH, "X_test.csv"))
    y_test = pd.read_csv(os.path.join(PROCESSED_PATH, "y_test.csv")).values.ravel()
    logger.info(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    return X_train, y_train, X_val, y_val, X_test, y_test


def create_objective(model_name, X_train, y_train, cv_folds=5):
    def objective(trial):
        if model_name == 'xgboost':
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 50, 300),
                'max_depth': trial.suggest_int('max_depth', 3, 10),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 10.0, log=True),
                'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 10.0, log=True)
            }
            model = xgb.XGBRegressor(**params, random_state=42, n_jobs=-1)
        elif model_name == 'rf':
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 50, 300),
                'max_depth': trial.suggest_int('max_depth', 5, 30),
                'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
                'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
                'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2', None])
            }
            model = RandomForestRegressor(**params, random_state=42, n_jobs=-1)
        elif model_name == 'mlp':
            n_layers = trial.suggest_int('n_layers', 1, 2)
            layers = tuple([trial.suggest_int(f'n_units_l{i}', 32, 128) for i in range(n_layers)])
            params = {
                'hidden_layer_sizes': layers,
                'activation': trial.suggest_categorical('activation', ['relu', 'tanh']),
                'alpha': trial.suggest_float('alpha', 1e-5, 1e-1, log=True),
                'learning_rate_init': trial.suggest_float('learning_rate_init', 1e-4, 1e-2, log=True),
                'batch_size': trial.suggest_categorical('batch_size', [32, 64, 128])
            }
            model = MLPRegressor(**params, random_state=42, max_iter=200, early_stopping=True)
        else:
            raise ValueError(f"Unknown model: {model_name}")
        kfold = KFold(n_splits=cv_folds, shuffle=True, random_state=42)
        scores = cross_val_score(model, X_train, y_train, cv=kfold, scoring='neg_mean_squared_error', n_jobs=1)
        return scores.mean()
    return objective


def evaluate_model(model, X, y, prefix="") -> dict:
    preds = model.predict(X)
    mse = mean_squared_error(y, preds)
    return {f'{prefix}mse': mse, f'{prefix}rmse': np.sqrt(mse),
            f'{prefix}mae': mean_absolute_error(y, preds), f'{prefix}r2': r2_score(y, preds)}


def train_model(model_name, n_trials=3, cv_folds=3, register_model=True) -> dict:
    logger.info("=" * 50)
    logger.info(f"Training {model_name.upper()}")
    logger.info("=" * 50)
    ensure_directories()
    X_train, y_train, X_val, y_val, X_test, y_test = load_processed_data()

    mlflow.set_experiment("BigMart_Sales_Prediction")
    with mlflow.start_run(run_name=f"{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
        mlflow.log_param("model_type", model_name)
        mlflow.log_param("n_trials", n_trials)
        mlflow.log_param("cv_folds", cv_folds)
        mlflow.log_param("train_samples", len(X_train))

        study = optuna.create_study(direction='maximize')
        study.optimize(create_objective(model_name, X_train, y_train, cv_folds), n_trials=n_trials, show_progress_bar=True)
        best_params = study.best_params
        logger.info(f"Best params: {best_params}")
        mlflow.log_params(best_params)

        if model_name == 'xgboost':
            model = xgb.XGBRegressor(**best_params, random_state=42, n_jobs=-1)
        elif model_name == 'rf':
            model = RandomForestRegressor(**best_params, random_state=42, n_jobs=-1)
        elif model_name == 'mlp':
            n_layers = best_params.pop('n_layers')
            layers = tuple([best_params.pop(f'n_units_l{i}') for i in range(n_layers)])
            best_params['hidden_layer_sizes'] = layers
            model = MLPRegressor(**best_params, random_state=42, max_iter=200, early_stopping=True)

        model.fit(X_train, y_train)

        val_metrics = evaluate_model(model, X_val, y_val, "val_")
        test_metrics = evaluate_model(model, X_test, y_test, "test_")
        logger.info(f"Val R²={val_metrics['val_r2']:.4f}, Test R²={test_metrics['test_r2']:.4f}")
        mlflow.log_metrics(val_metrics)
        mlflow.log_metrics(test_metrics)

        if model_name == 'xgboost':
            mlflow.xgboost.log_model(model, "model")
        else:
            mlflow.sklearn.log_model(model, "model")

        model_path = os.path.join(MODELS_PATH, f"{model_name}_model.pkl")
        joblib.dump(model, model_path)
        mlflow.log_artifact(model_path)

        if register_model:
            try:
                mlflow.register_model(f"runs:/{mlflow.active_run().info.run_id}/model", f"bigmart_sales_{model_name}")
            except Exception as e:
                logger.warning(f"Registration failed: {e}")

        run_id = mlflow.active_run().info.run_id

    return {'model_name': model_name, 'best_params': best_params,
            'val_metrics': val_metrics, 'test_metrics': test_metrics,
            'model_path': model_path, 'mlflow_run_id': run_id}


def train_all_models(n_trials=3) -> list:
    results = []
    for name in ['rf', 'xgboost', 'mlp']:
        try:
            trials = 2 if name == 'mlp' else n_trials
            results.append(train_model(name, n_trials=trials, cv_folds=3))
        except Exception as e:
            logger.error(f"Failed {name}: {e}")
    if results:
        best = max(results, key=lambda x: x['test_metrics']['test_r2'])
        logger.info(f"\nBest: {best['model_name']} Test R²={best['test_metrics']['test_r2']:.4f}")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=['xgboost', 'rf', 'mlp', 'all'], default='all')
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--cv-folds", type=int, default=5)
    args = parser.parse_args()
    try:
        if args.model == 'all':
            train_all_models(n_trials=args.trials)
        else:
            train_model(args.model, n_trials=args.trials, cv_folds=args.cv_folds)
        print("\nTraining completed!")
    except Exception as e:
        logger.error(f"Training failed: {e}")
        exit(1)
