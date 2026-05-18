"""
src/api/main.py
----------------
FastAPI production application serving real-time SKU demand predictions.
"""

from fastapi import FastAPI, HTTPException, status, Security, Depends
from fastapi.security.api_key import APIKeyHeader
from pydantic import BaseModel
from typing import List, Optional
import os
import pandas as pd
import numpy as np
import xgboost as xgb
from datetime import date

app = FastAPI(
    title="Hyperlocal Demand Forecasting API",
    description="Serves SKU-level pin-code demand predictions.",
    version="1.0.0"
)

# --- Authentication Configuration ---
API_KEY_NAME = "X-API-Key"
API_KEY = os.getenv("API_KEY", "smartstock_secret_key_2026")
api_key_header = APIKeyHeader(name=API_KEY_NAME, auto_error=False)

def get_api_key(header_value: str = Security(api_key_header)):
    if header_value == API_KEY:
        return header_value
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or missing X-API-Key header"
    )

MODEL_PATH = "models/xgboost_best.json"
FEATURES_PATH = "data/processed/sales_features.csv"

# Global references for loaded model and data
model = None
df_features = None
model_loaded = False

@app.on_event("startup")
def load_assets():
    global model, df_features, model_loaded
    
    # 1. Load historical feature engineered dataset if available
    if os.path.exists(FEATURES_PATH):
        try:
            df_features = pd.read_csv(FEATURES_PATH)
            # Ensure date column is parsed
            df_features["date"] = pd.to_datetime(df_features["date"])
            print(f"Loaded {len(df_features):,} rows of historical features.")
        except Exception as e:
            print(f"Failed to load historical features: {e}")
            
    # 2. Load model
    if os.path.exists(MODEL_PATH):
        try:
            model = xgb.XGBRegressor()
            model.load_model(MODEL_PATH)
            model_loaded = True
            print("Successfully loaded XGBoost prediction model.")
        except Exception as e:
            print(f"Failed to load model: {e}")
            model_loaded = False
    else:
        print("Model file not found. Model will need to be trained first.")
        model_loaded = False

class PredictRequest(BaseModel):
    product: str
    pincode: str
    weather: Optional[str] = "Sunny"
    date: Optional[str] = None
    sales_lag_7d: Optional[float] = None

class BatchItem(BaseModel):
    product: str
    pincode: str
    weather: Optional[str] = "Sunny"
    date: Optional[str] = None
    sales_lag_7d: Optional[float] = None

class BatchPredictRequest(BaseModel):
    items: List[BatchItem]

def prepare_features(
    product: str, 
    pincode: str, 
    weather: str, 
    query_date_str: Optional[str], 
    sales_lag_7d_override: Optional[float]
) -> tuple:
    # 1. Parse date or default to today
    if query_date_str:
        q_date = pd.to_datetime(query_date_str)
    else:
        q_date = pd.to_datetime(date.today())
        
    # 2. Base calendar features
    day_of_week = q_date.dayofweek
    month = q_date.month
    quarter = q_date.quarter
    day_of_month = q_date.day
    week_of_year = int(q_date.isocalendar().week)
    is_weekend = 1 if day_of_week >= 5 else 0
    is_month_end = 1 if q_date.is_month_end else 0
    
    # 3. Festival flags
    diwali_dates = {"2024-10-31", "2024-11-01", "2024-11-02", "2024-11-03", 
                    "2025-10-18", "2025-10-19", "2025-10-20", "2025-10-21"}
    holi_dates = {"2024-03-24", "2024-03-25", "2025-03-13", "2025-03-14", "2025-03-15"}
    eid_dates = {"2024-04-10", "2024-04-11", "2025-03-30", "2025-03-31"}
    
    date_str = q_date.strftime("%Y-%m-%d")
    is_diwali = 1 if date_str in diwali_dates else 0
    is_holi = 1 if date_str in holi_dates else 0
    is_eid = 1 if date_str in eid_dates else 0
    is_christmas = 1 if (month == 12 and q_date.day in [24, 25]) else 0
    is_independence = 1 if (month == 8 and q_date.day == 15) else 0
    is_republic = 1 if (month == 1 and q_date.day == 26) else 0
    
    # 4. Product encoded
    prod_formatted = product.strip().title()
    PRODUCTS_ORDERED = ["Bread", "Chips", "Eggs", "Fruits", "Milk", "Rice", "Soft drinks", "Vegetables"]
    if prod_formatted in PRODUCTS_ORDERED:
        product_encoded = PRODUCTS_ORDERED.index(prod_formatted)
    else:
        product_encoded = 0
        
    # 5. Weather encoding
    weather_Sunny = 1 if weather == "Sunny" else 0
    weather_Cloudy = 1 if weather == "Cloudy" else 0
    weather_Rainy = 1 if weather == "Rainy" else 0
    weather_Windy = 1 if weather == "Windy" else 0
    
    # 6. Fetch historical features and target encoding
    sales_lag_7d = 100.0
    sales_lag_14d = 100.0
    sales_lag_21d = 100.0
    sales_lag_30d = 100.0
    sales_rolling_mean_7d = 100.0
    sales_rolling_std_7d = 10.0
    sales_rolling_mean_30d = 100.0
    sales_rolling_std_30d = 10.0
    pincode_encoded = 100.0
    
    if df_features is not None:
        # Pincode target encoding lookup
        pin_str = str(pincode).strip()
        pin_matches = df_features[df_features["pincode"].astype(str) == pin_str]
        if not pin_matches.empty:
            pincode_encoded = float(pin_matches["pincode_encoded"].iloc[0])
            
            # Product match lookup
            prod_matches = pin_matches[pin_matches["product"] == prod_formatted]
            if not prod_matches.empty:
                latest_row = prod_matches.sort_values("date").iloc[-1]
                sales_lag_7d = float(latest_row["sales_lag_7d"])
                sales_lag_14d = float(latest_row["sales_lag_14d"])
                sales_lag_21d = float(latest_row["sales_lag_21d"])
                sales_lag_30d = float(latest_row["sales_lag_30d"])
                sales_rolling_mean_7d = float(latest_row["sales_rolling_mean_7d"])
                sales_rolling_std_7d = float(latest_row["sales_rolling_std_7d"])
                sales_rolling_mean_30d = float(latest_row["sales_rolling_mean_30d"])
                sales_rolling_std_30d = float(latest_row["sales_rolling_std_30d"])
                
    # 7. Apply lag override if requested
    if sales_lag_7d_override is not None:
        sales_lag_7d = sales_lag_7d_override
        
    data_dict = {
        "day_of_week": [day_of_week],
        "month": [month],
        "quarter": [quarter],
        "day_of_month": [day_of_month],
        "week_of_year": [week_of_year],
        "is_weekend": [is_weekend],
        "is_month_end": [is_month_end],
        "sales_lag_7d": [sales_lag_7d],
        "sales_lag_14d": [sales_lag_14d],
        "sales_lag_21d": [sales_lag_21d],
        "sales_lag_30d": [sales_lag_30d],
        "sales_rolling_mean_7d": [sales_rolling_mean_7d],
        "sales_rolling_std_7d": [sales_rolling_std_7d],
        "sales_rolling_mean_30d": [sales_rolling_mean_30d],
        "sales_rolling_std_30d": [sales_rolling_std_30d],
        "pincode_encoded": [pincode_encoded],
        "is_diwali_period": [is_diwali],
        "is_holi_period": [is_holi],
        "is_eid_period": [is_eid],
        "is_christmas_period": [is_christmas],
        "is_independence_period": [is_independence],
        "is_republic_period": [is_republic],
        "product_encoded": [product_encoded],
        "weather_Sunny": [weather_Sunny],
        "weather_Cloudy": [weather_Cloudy],
        "weather_Rainy": [weather_Rainy],
        "weather_Windy": [weather_Windy]
    }
    
    df_pred = pd.DataFrame(data_dict)
    is_festive = bool(is_diwali or is_holi or is_eid or is_christmas)
    return df_pred, is_festive, date_str

@app.get("/")
def read_root():
    return {"status": "ok", "app": "hyperlocal-demand-forecasting"}

@app.post("/predict")
def predict(req: PredictRequest, api_key: str = Depends(get_api_key)):
    global model, model_loaded
    if not model_loaded or model is None:
        # Dynamically attempt reload in case training finished in background
        load_assets()
        if not model_loaded or model is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model is not trained or loaded yet."
            )
            
    try:
        df_pred, is_festive, date_str = prepare_features(
            req.product, req.pincode, req.weather, req.date, req.sales_lag_7d
        )
        prediction = float(model.predict(df_pred)[0])
        prediction = max(0.0, prediction) # clip negative predictions
        
        # Calculate confidence intervals
        conf_width = 15.0
        confidence_low = max(0.0, prediction - conf_width)
        confidence_high = prediction + conf_width
        
        return {
            "product": req.product,
            "pincode": req.pincode,
            "date": date_str,
            "predicted_sales": int(round(prediction)),
            "confidence_low": int(round(confidence_low)),
            "confidence_high": int(round(confidence_high)),
            "is_festival_period": is_festive,
            "model_version": "xgboost_v1"
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction error: {str(e)}"
        )

@app.post("/predict/batch")
def predict_batch(req: BatchPredictRequest, api_key: str = Depends(get_api_key)):
    global model, model_loaded
    if not model_loaded or model is None:
        load_assets()
        if not model_loaded or model is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model is not trained or loaded yet."
            )
            
    results = []
    for item in req.items:
        try:
            df_pred, is_festive, date_str = prepare_features(
                item.product, item.pincode, item.weather, item.date, item.sales_lag_7d
            )
            prediction = float(model.predict(df_pred)[0])
            prediction = max(0.0, prediction)
            
            conf_width = 15.0
            confidence_low = max(0.0, prediction - conf_width)
            confidence_high = prediction + conf_width
            
            results.append({
                "product": item.product,
                "pincode": item.pincode,
                "date": date_str,
                "predicted_sales": int(round(prediction)),
                "confidence_low": int(round(confidence_low)),
                "confidence_high": int(round(confidence_high)),
                "is_festival_period": is_festive,
                "model_version": "xgboost_v1"
            })
        except Exception as e:
            # Append error placeholders or skip, let's append fallback
            results.append({
                "product": item.product,
                "pincode": item.pincode,
                "error": f"Prediction failed: {str(e)}"
            })
            
    return results
