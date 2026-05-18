"""
tests/test_pipeline.py
----------------------
Unit tests covering preprocessing, feature engineering, and the API.

Usage:
    pytest tests/ -v
"""

import pytest
import pandas as pd
import numpy as np
from datetime import date, timedelta
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


# ===== PREPROCESSING TESTS =====

def make_raw_df():
    return pd.DataFrame({
        "date":    ["2024-01-01", "2024-01-01", "2024-01-02", None, "2024-01-03"],
        "product": ["Milk", "milk ", "Chips", "Rice", "Milk"],
        "pincode": ["560001", "560001", "560034", "560001", "560001"],
        "sales":   [100, 100, 200, None, -10],
        "price":   [52, 52, 20, 50, 52],
        "weather": ["Sunny", "Sunny", "Rainy", "Cloudy", None],
        "holiday": ["No", "No", "Yes", "No", "No"],
    })


class TestPreprocess:
    def test_clean_removes_null_dates(self):
        from src.data.preprocess import clean
        df = make_raw_df()
        result = clean(df)
        assert result["date"].isna().sum() == 0

    def test_clean_removes_null_sales(self):
        from src.data.preprocess import clean
        df = make_raw_df()
        result = clean(df)
        assert result["sales"].isna().sum() == 0

    def test_clean_clips_negative_sales(self):
        from src.data.preprocess import clean
        df = make_raw_df()
        result = clean(df)
        assert (result["sales"] >= 0).all()

    def test_clean_strips_product_names(self):
        from src.data.preprocess import clean
        df = make_raw_df()
        result = clean(df)
        assert all(p == p.strip().title() for p in result["product"])

    def test_clean_removes_duplicates(self):
        from src.data.preprocess import clean
        df = make_raw_df()
        result = clean(df)
        assert result.duplicated(subset=["date", "product", "pincode"]).sum() == 0

    def test_outlier_capper_does_not_remove_rows(self):
        from src.data.preprocess import clean, handle_outliers
        df = make_raw_df()
        clean_df = clean(df)
        n_before = len(clean_df)
        result = handle_outliers(clean_df)
        assert len(result) == n_before


# ===== FEATURE ENGINEERING TESTS =====

def make_clean_df(n: int = 90):
    dates    = pd.date_range("2024-01-01", periods=n, freq="D")
    products = ["Milk"] * n
    pincodes = ["560001"] * n
    sales    = np.random.randint(80, 150, n)
    return pd.DataFrame({
        "date":    dates, "product": products, "pincode": pincodes,
        "sales":   sales, "price": 52, "weather": "Sunny", "holiday": "No",
    })


class TestFeatures:
    def test_calendar_columns_created(self):
        from src.features.engineer import add_calendar_features
        df = make_clean_df()
        result = add_calendar_features(df)
        for col in ["day_of_week", "month", "is_weekend", "quarter"]:
            assert col in result.columns, f"Missing column: {col}"

    def test_lag_features_created(self):
        from src.features.engineer import add_lag_features
        df = make_clean_df()
        result = add_lag_features(df)
        for lag in [7, 14, 21, 30]:
            assert f"sales_lag_{lag}d" in result.columns

    def test_lag_7d_correct_value(self):
        from src.features.engineer import add_lag_features
        df = make_clean_df()
        df["sales"] = range(len(df))  # deterministic sales
        result = add_lag_features(df)
        # Row 10 should have lag_7d = row 3's sales = 3
        assert result.iloc[10]["sales_lag_7d"] == pytest.approx(3, abs=0.5)

    def test_rolling_features_created(self):
        from src.features.engineer import add_rolling_features
        df = make_clean_df()
        df = __import__("src.features.engineer", fromlist=["add_lag_features"]).add_lag_features(df)
        result = add_rolling_features(df)
        for col in ["sales_rolling_mean_7d", "sales_rolling_mean_30d"]:
            assert col in result.columns

    def test_festival_flags_binary(self):
        from src.features.engineer import add_festival_flags
        df = make_clean_df()
        result = add_festival_flags(df)
        flag_cols = [c for c in result.columns if c.startswith("is_") and "period" in c]
        assert len(flag_cols) > 0
        for col in flag_cols:
            assert result[col].isin([0, 1]).all(), f"{col} has non-binary values"

    def test_weather_encoding_creates_dummies(self):
        from src.features.engineer import add_weather_encoding
        df = make_clean_df()
        result = add_weather_encoding(df)
        weather_cols = [c for c in result.columns if c.startswith("weather_")]
        assert len(weather_cols) > 0


# ===== API TESTS =====

class TestAPI:
    @pytest.fixture
    def client(self):
        from fastapi.testclient import TestClient
        from src.api.main import app
        return TestClient(app)

    def test_health_endpoint(self, client):
        r = client.get("/")
        assert r.status_code == 200
        data = r.json()
        assert "status" in data
        assert data["status"] == "ok"

    def test_predict_returns_200_or_503(self, client):
        payload = {
            "product":      "Milk",
            "pincode":      "560001",
            "weather":      "Sunny",
            "sales_lag_7d": 110.0,
        }
        r = client.post("/predict", json=payload)
        # 200 if model loaded, 503 if training hasn't run yet
        assert r.status_code in [200, 503]

    def test_predict_response_schema(self, client):
        payload = {"product": "Chips", "pincode": "560034", "weather": "Rainy"}
        r = client.post("/predict", json=payload)
        if r.status_code == 200:
            data = r.json()
            assert "predicted_sales"  in data
            assert "confidence_low"   in data
            assert "confidence_high"  in data
            assert "model_version"    in data
            assert data["predicted_sales"] >= 0
            assert data["confidence_low"] <= data["predicted_sales"] <= data["confidence_high"]

    def test_batch_predict(self, client):
        payload = {"items": [
            {"product": "Milk",  "pincode": "560001"},
            {"product": "Chips", "pincode": "560034"},
        ]}
        r = client.post("/predict/batch", json=payload)
        assert r.status_code in [200, 503]
        if r.status_code == 200:
            assert isinstance(r.json(), list)
            assert len(r.json()) == 2


# ===== DRIFT DETECTION TESTS =====

class TestDrift:
    def test_psi_no_drift(self):
        from src.monitoring.drift import detect_drift_manual
        rng = np.random.default_rng(0)
        ref  = pd.DataFrame({"sales": rng.normal(100, 10, 500), "sales_lag_7d": rng.normal(100, 10, 500),
                              "sales_lag_14d": rng.normal(100, 10, 500),
                              "sales_rolling_mean_7d": rng.normal(100, 10, 500),
                              "pincode_encoded": rng.normal(180, 20, 500)})
        prod = pd.DataFrame({"sales": rng.normal(100, 10, 500), "sales_lag_7d": rng.normal(100, 10, 500),
                              "sales_lag_14d": rng.normal(100, 10, 500),
                              "sales_rolling_mean_7d": rng.normal(100, 10, 500),
                              "pincode_encoded": rng.normal(180, 20, 500)})
        result = detect_drift_manual(ref, prod)
        for col, info in result.items():
            assert info["drift_level"] in ["none", "moderate"]

    def test_psi_detects_severe_drift(self):
        from src.monitoring.drift import detect_drift_manual
        rng = np.random.default_rng(0)
        ref  = pd.DataFrame({"sales": rng.normal(100, 10, 500), "sales_lag_7d": rng.normal(100, 10, 500),
                              "sales_lag_14d": rng.normal(100, 10, 500),
                              "sales_rolling_mean_7d": rng.normal(100, 10, 500),
                              "pincode_encoded": rng.normal(180, 20, 500)})
        # Strong distribution shift
        prod = pd.DataFrame({"sales": rng.normal(200, 10, 500), "sales_lag_7d": rng.normal(200, 10, 500),
                              "sales_lag_14d": rng.normal(200, 10, 500),
                              "sales_rolling_mean_7d": rng.normal(200, 10, 500),
                              "pincode_encoded": rng.normal(320, 20, 500)})
        result = detect_drift_manual(ref, prod)
        severe = [k for k, v in result.items() if v.get("drift_level") == "severe"]
        assert len(severe) >= 2

    def test_mape_alert_triggers(self):
        from src.monitoring.drift import check_mape_degradation
        preds   = np.array([100.0] * 50)
        actuals = np.array([140.0] * 50)  # 40% MAPE
        result  = check_mape_degradation(preds, actuals)
        assert result["alert"] is True
        assert result["mape"] > 20

    def test_mape_no_alert(self):
        from src.monitoring.drift import check_mape_degradation
        preds   = np.array([100.0] * 50)
        actuals = np.array([105.0] * 50)  # 5% MAPE
        result  = check_mape_degradation(preds, actuals)
        assert result["alert"] is False
