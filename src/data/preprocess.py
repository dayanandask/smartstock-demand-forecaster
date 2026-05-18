"""
src/data/preprocess.py
-----------------------
Data cleaning and outlier handling utilities.
"""

import pandas as pd
import numpy as np

def clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cleans raw sales data:
    - Removes rows with missing dates or sales.
    - Clips negative sales to 0.
    - Strips and formats product names (Title Case).
    - Converts date column to datetime.
    - Removes duplicates based on [date, product, pincode].
    """
    df = df.copy()
    
    # Remove null dates and sales
    df = df.dropna(subset=["date", "sales"])
    
    # Convert date to datetime
    df["date"] = pd.to_datetime(df["date"])
    
    # Clip negative sales to 0
    df["sales"] = df["sales"].clip(lower=0)
    
    # Format product names
    df["product"] = df["product"].astype(str).str.strip().str.title()
    
    # Remove duplicates
    df = df.drop_duplicates(subset=["date", "product", "pincode"])
    
    return df

def handle_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Caps outliers in the sales data using 99th percentile capping per product-pincode.
    Does not remove any rows.
    """
    df = df.copy()
    
    # Cap sales at the 99th percentile for each product and pincode combination
    for (product, pincode), group in df.groupby(["product", "pincode"]):
        if len(group) > 10:
            q_cap = group["sales"].quantile(0.99)
            idx = df[(df["product"] == product) & (df["pincode"] == pincode)].index
            df.loc[idx, "sales"] = df.loc[idx, "sales"].clip(upper=q_cap)
            
    return df

if __name__ == "__main__":
    import os
    os.makedirs("data/processed", exist_ok=True)
    raw_path = "data/raw/sales.csv"
    processed_path = "data/processed/sales_clean.csv"
    
    if os.path.exists(raw_path):
        print(f"Reading raw data from {raw_path}...")
        df_raw = pd.read_csv(raw_path)
        df_clean = clean(df_raw)
        df_outliers = handle_outliers(df_clean)
        df_outliers.to_csv(processed_path, index=False)
        print(f"Preprocessing complete. Saved to {processed_path} ({len(df_outliers):,} rows)")
    else:
        print(f"Error: {raw_path} not found. Please run generate_sample_data.py first.")

