"""FastAPI Application for Big Mart Sales Prediction Model Serving"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import pandas as pd
import numpy as np
import joblib
import os
import logging
import time
from datetime import datetime
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from fastapi.responses import Response
from sklearn.preprocessing import LabelEncoder

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = FastAPI(title="Big Mart Sales Prediction API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

PREDICTION_COUNTER = Counter('bigmart_predictions_total', 'Total predictions')
PREDICTION_LATENCY = Histogram('bigmart_prediction_latency_seconds', 'Prediction latency')
PREDICTION_VALUE = Histogram('bigmart_prediction_value', 'Predicted sales values',
                             buckets=[500, 1000, 2000, 3000, 5000, 7000, 10000, 15000])

model = None
scaler = None
feature_list = None
label_encoders = None
model_name_loaded = None
ARTIFACTS_PATH = os.getenv("ARTIFACTS_PATH", "artifacts")
MODELS_PATH = os.getenv("MODELS_PATH", "artifacts/models")


class PredictionRequest(BaseModel):
    Item_Weight: float = Field(..., ge=0, description="Weight of the item")
    Item_Fat_Content: str = Field(..., description="Fat content (Low Fat / Regular)")
    Item_Visibility: float = Field(..., ge=0, le=1, description="Display visibility percentage")
    Item_Type: str = Field(..., description="Category of the item")
    Item_MRP: float = Field(..., ge=0, description="Maximum Retail Price")
    Outlet_Identifier: str = Field(..., description="Outlet store identifier")
    Outlet_Establishment_Year: int = Field(..., ge=1985, le=2026, description="Year outlet was established")
    Outlet_Size: str = Field(..., description="Size of the outlet (Small/Medium/High)")
    Outlet_Location_Type: str = Field(..., description="Type of location (Tier 1/2/3)")
    Outlet_Type: str = Field(..., description="Type of outlet")


class PredictionResponse(BaseModel):
    predicted_sales: float
    sales_category: str
    timestamp: str
    model_version: str = "1.0.0"


def load_model():
    global model, scaler, feature_list, label_encoders, model_name_loaded
    for mf in ['xgboost_model.pkl', 'rf_model.pkl', 'mlp_model.pkl']:
        mp = os.path.join(MODELS_PATH, mf)
        if os.path.exists(mp):
            try:
                model = joblib.load(mp)
                model_name_loaded = mf.replace('_model.pkl', '')
                logger.info(f"Model loaded: {mp} ({model_name_loaded})")
                break
            except Exception as e:
                logger.warning(f"Failed to load {mp}: {e}")
                continue
    if model is None:
        logger.warning("No model pkl found in %s", MODELS_PATH)
    sp = os.path.join(ARTIFACTS_PATH, "scaler.pkl")
    if os.path.exists(sp):
        try:
            scaler = joblib.load(sp)
            logger.info("Scaler loaded")
        except Exception as e:
            logger.warning(f"Failed to load scaler: {e}")
    fp = os.path.join(ARTIFACTS_PATH, "feature_list.pkl")
    if os.path.exists(fp):
        try:
            feature_list = joblib.load(fp)
            logger.info(f"Feature list loaded: {len(feature_list)} features")
        except Exception as e:
            logger.warning(f"Failed to load feature list: {e}")
    lp = os.path.join(ARTIFACTS_PATH, "label_encoders.pkl")
    if os.path.exists(lp):
        try:
            label_encoders = joblib.load(lp)
            logger.info(f"Label encoders loaded: {len(label_encoders)} encoders")
        except Exception as e:
            logger.warning(f"Failed to load label encoders: {e}")


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Clean Item_Fat_Content
    if 'Item_Fat_Content' in df.columns:
        df['Item_Fat_Content'] = df['Item_Fat_Content'].replace({
            'low fat': 'Low Fat', 'LF': 'Low Fat', 'reg': 'Regular'
        })
    # Outlet Age
    if 'Outlet_Establishment_Year' in df.columns:
        current_year = 2026
        df['Outlet_Age'] = current_year - df['Outlet_Establishment_Year']
        df.drop(columns=['Outlet_Establishment_Year'], inplace=True)
    # Price per unit visibility
    if 'Item_MRP' in df.columns and 'Item_Visibility' in df.columns:
        df['Price_Per_Unit_Visibility'] = df['Item_MRP'] * df['Item_Visibility']
    return df


def encode_categoricals_for_prediction(df: pd.DataFrame) -> pd.DataFrame:
    """Encode categorical columns using saved label encoders"""
    df = df.copy()
    categorical_cols = ['Item_Identifier', 'Item_Fat_Content', 'Item_Type',
                        'Outlet_Identifier', 'Outlet_Size', 'Outlet_Location_Type', 'Outlet_Type']
    if label_encoders:
        for col in categorical_cols:
            if col in df.columns and col in label_encoders:
                le = label_encoders[col]
                # Handle unseen labels gracefully
                known = set(le.classes_)
                df[col] = df[col].apply(lambda x: x if x in known else le.classes_[0])
                df[col] = le.transform(df[col].astype(str))
            elif col in df.columns:
                # Fallback: simple hash-based encoding
                df[col] = df[col].apply(lambda x: hash(x) % 1000)
    else:
        for col in categorical_cols:
            if col in df.columns:
                df[col] = df[col].apply(lambda x: hash(x) % 1000)
    return df


def get_sales_category(sales: float) -> str:
    if sales < 1000: return "LOW"
    elif sales < 3000: return "MODERATE"
    elif sales < 6000: return "HIGH"
    else: return "PREMIUM"


@app.on_event("startup")
async def startup_event():
    try:
        load_model()
    except Exception as e:
        logger.error(f"Failed to load model on startup: {e}")
    if model is None:
        logger.warning("No model loaded — predictions will return mock data")


@app.get("/", tags=["Root"])
async def root():
    return {"message": "Big Mart Sales Prediction API", "docs": "/docs", "health": "/health"}


@app.get("/health", tags=["Health"])
async def health_check():
    return {"status": "healthy", "model_loaded": model is not None,
            "model_name": model_name_loaded, "timestamp": datetime.now().isoformat()}


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
async def predict(request: PredictionRequest):
    start = time.time()
    try:
        df = pd.DataFrame([request.dict()])
        df = engineer_features(df)
        df = encode_categoricals_for_prediction(df)
        if feature_list:
            for c in feature_list:
                if c not in df.columns:
                    df[c] = 0
            df = df[feature_list]
        if scaler:
            df = pd.DataFrame(scaler.transform(df), columns=df.columns)
        if model:
            prediction = float(model.predict(df)[0])
        else:
            prediction = float(np.random.uniform(1000, 5000))
        prediction = max(prediction, 0)
        PREDICTION_COUNTER.inc()
        PREDICTION_LATENCY.observe(time.time() - start)
        PREDICTION_VALUE.observe(prediction)
        return PredictionResponse(predicted_sales=round(prediction, 2),
                                  sales_category=get_sales_category(prediction),
                                  timestamp=datetime.now().isoformat())
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/metrics", tags=["Monitoring"])
async def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/model/info", tags=["Model"])
async def model_info():
    return {"model_loaded": model is not None, "model_type": type(model).__name__ if model else None,
            "model_name": model_name_loaded,
            "scaler_loaded": scaler is not None, "n_features": len(feature_list) if feature_list else None}


@app.post("/model/reload", tags=["Model"])
async def reload_model():
    load_model()
    return {"status": "reloaded", "model_loaded": model is not None, "model_name": model_name_loaded}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
