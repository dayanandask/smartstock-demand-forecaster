"""
src/monitoring/drift.py
-------------------------
Monitoring utilities to detect data drift and model degradation.
"""

import numpy as np
import pandas as pd

def calculate_psi(expected, actual, num_bins=10):
    """
    Computes the Population Stability Index (PSI) between two numeric distributions.
    """
    expected = np.array(expected)
    actual = np.array(actual)
    
    # Define bin edges using percentiles of reference (expected) data
    percentiles = np.linspace(0, 100, num_bins + 1)
    try:
        bins = np.percentile(expected, percentiles)
        bins = np.unique(bins) # deduplicate edges
        
        if len(bins) < 2:
            return 0.0
            
        # Compute frequency counts in each bin
        expected_counts, _ = np.histogram(expected, bins=bins)
        actual_counts, _ = np.histogram(actual, bins=bins)
        
        # Convert to proportions
        expected_props = expected_counts / len(expected)
        actual_props = actual_counts / len(actual)
        
        # Avoid zero proportions for log stability
        expected_props = np.where(expected_props == 0, 0.0001, expected_props)
        actual_props = np.where(actual_props == 0, 0.0001, actual_props)
        
        # Calculate PSI
        psi_value = np.sum((actual_props - expected_props) * np.log(actual_props / expected_props))
        return float(psi_value)
    except Exception:
        return 0.0

def detect_drift_manual(ref_df: pd.DataFrame, prod_df: pd.DataFrame) -> dict:
    """
    Compares reference and production dataframes using PSI.
    Checks features: sales, sales_lag_7d, sales_lag_14d, sales_rolling_mean_7d, pincode_encoded.
    """
    features = ["sales", "sales_lag_7d", "sales_lag_14d", "sales_rolling_mean_7d", "pincode_encoded"]
    results = {}
    
    for feature in features:
        if feature in ref_df.columns and feature in prod_df.columns:
            psi_val = calculate_psi(ref_df[feature], prod_df[feature])
            
            # Map PSI to drift levels
            if psi_val < 0.1:
                level = "none"
            elif psi_val < 0.25:
                level = "moderate"
            else:
                level = "severe"
                
            results[feature] = {
                "psi": psi_val,
                "drift_level": level
            }
            
    return results

def check_mape_degradation(preds: np.ndarray, actuals: np.ndarray) -> dict:
    """
    Computes MAPE and triggers an alert if it degrades above 20%.
    """
    preds = np.array(preds)
    actuals = np.array(actuals)
    
    # Filter non-zero actual sales
    mask = actuals != 0
    if np.sum(mask) == 0:
        mape_val = 0.0
    else:
        mape_val = np.mean(np.abs((actuals[mask] - preds[mask]) / actuals[mask])) * 100
        
    return {
        "mape": float(mape_val),
        "alert": bool(mape_val > 20.0)
    }
