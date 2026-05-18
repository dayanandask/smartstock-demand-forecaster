"""
src/features/engineer.py
-------------------------
Feature engineering pipeline for demand forecasting.
"""

import pandas as pd
import numpy as np

def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adds calendar-based features from the date column."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df["day_of_week"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["quarter"] = df["date"].dt.quarter
    df["day_of_month"] = df["date"].dt.day
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_month_end"] = df["date"].dt.is_month_end.astype(int)
    return df

def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adds historical lag sales features grouped by product and pincode."""
    df = df.copy()
    df = df.sort_values("date")
    for lag in [7, 14, 21, 30]:
        df[f"sales_lag_{lag}d"] = df.groupby(["product", "pincode"])["sales"].shift(lag)
    return df

def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adds rolling statistics on lagged sales to avoid target leakage."""
    df = df.copy()
    df = df.sort_values("date")
    
    # We use sales_lag_7d as base for rolling stats to prevent lookahead/target leakage
    df["sales_rolling_mean_7d"] = df.groupby(["product", "pincode"])["sales_lag_7d"].transform(
        lambda x: x.rolling(window=7, min_periods=1).mean()
    )
    df["sales_rolling_std_7d"] = df.groupby(["product", "pincode"])["sales_lag_7d"].transform(
        lambda x: x.rolling(window=7, min_periods=1).std()
    ).fillna(0)
    
    df["sales_rolling_mean_30d"] = df.groupby(["product", "pincode"])["sales_lag_7d"].transform(
        lambda x: x.rolling(window=30, min_periods=1).mean()
    )
    df["sales_rolling_std_30d"] = df.groupby(["product", "pincode"])["sales_lag_7d"].transform(
        lambda x: x.rolling(window=30, min_periods=1).std()
    ).fillna(0)
    
    return df

def add_festival_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Adds binary flags for major Indian holiday/festival periods."""
    df = df.copy()
    dates_str = df["date"].dt.strftime("%Y-%m-%d")
    
    # Diwali period
    diwali_dates = {"2024-10-31", "2024-11-01", "2024-11-02", "2024-11-03", 
                    "2025-10-18", "2025-10-19", "2025-10-20", "2025-10-21"}
    df["is_diwali_period"] = dates_str.isin(diwali_dates).astype(int)
    
    # Holi period
    holi_dates = {"2024-03-24", "2024-03-25", "2025-03-13", "2025-03-14", "2025-03-15"}
    df["is_holi_period"] = dates_str.isin(holi_dates).astype(int)
    
    # Eid period
    eid_dates = {"2024-04-10", "2024-04-11", "2025-03-30", "2025-03-31"}
    df["is_eid_period"] = dates_str.isin(eid_dates).astype(int)
    
    # Christmas period
    df["is_christmas_period"] = ((df["date"].dt.month == 12) & (df["date"].dt.day.isin([24, 25]))).astype(int)
    
    # Independence Day period
    df["is_independence_period"] = ((df["date"].dt.month == 8) & (df["date"].dt.day == 15)).astype(int)
    
    # Republic Day period
    df["is_republic_period"] = ((df["date"].dt.month == 1) & (df["date"].dt.day == 26)).astype(int)
    
    return df

def add_weather_encoding(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encodes weather conditions robustly."""
    df = df.copy()
    # List of known weather conditions to guarantee column presence
    known_weathers = ["Sunny", "Cloudy", "Rainy", "Windy"]
    for weather in known_weathers:
        df[f"weather_{weather}"] = (df["weather"] == weather).astype(int)
    return df

if __name__ == "__main__":
    import os
    clean_path = "data/processed/sales_clean.csv"
    features_path = "data/processed/sales_features.csv"
    
    if os.path.exists(clean_path):
        print(f"Reading cleaned data from {clean_path}...")
        df = pd.read_csv(clean_path, parse_dates=["date"])
        
        # Apply pipeline functions
        df = add_calendar_features(df)
        df = add_lag_features(df)
        df = add_rolling_features(df)
        df = add_festival_flags(df)
        df = add_weather_encoding(df)
        
        # Target encode the pincode by computing average sales per pincode
        df["pincode_encoded"] = df.groupby("pincode")["sales"].transform("mean")
        
        df.to_csv(features_path, index=False)
        print(f"Feature engineering complete. Saved to {features_path} ({len(df):,} rows)")
    else:
        print(f"Error: {clean_path} not found. Please run preprocess.py first.")
