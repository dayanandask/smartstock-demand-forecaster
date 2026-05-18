"""
generate_sample_data.py
-----------------------
Generates a realistic sample sales CSV for testing the pipeline
without needing a real dataset.

Usage:
    python generate_sample_data.py
"""

import pandas as pd
import numpy as np
import os

PRODUCTS = ["Milk", "Rice", "Chips", "Soft drinks", "Bread", "Eggs", "Vegetables", "Fruits"]
PINCODES = ["560001", "560034", "560068", "400001", "110001"]
WEATHERS = ["Sunny", "Cloudy", "Rainy", "Windy"]

BASE_SALES = {
    "Milk": 120, "Rice": 80, "Chips": 200, "Soft drinks": 160,
    "Bread": 100, "Eggs": 90,  "Vegetables": 130, "Fruits": 75,
}

BASE_PRICE = {
    "Milk": 52, "Rice": 45, "Chips": 20, "Soft drinks": 35,
    "Bread": 38, "Eggs": 60, "Vegetables": 40, "Fruits": 80,
}

FESTIVAL_DATES = {
    "2024-11-01", "2024-11-02",  # Diwali
    "2024-03-25", "2024-03-24",  # Holi
    "2024-12-25", "2024-12-24",  # Christmas
    "2024-08-15",                # Independence
    "2024-01-26",                # Republic
    "2025-03-14",                # Holi
    "2025-10-20", "2025-10-19",  # Diwali
}

def generate(n_days: int = 365 * 2, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    records = []

    dates = pd.date_range(end="2025-12-31", periods=n_days, freq="D")

    for product in PRODUCTS:
        for pincode in PINCODES:
            base    = BASE_SALES[product]
            price   = BASE_PRICE[product]
            # Pincode modifier (some areas have higher demand)
            pin_mod = {"560001": 1.0, "560034": 0.85, "560068": 0.70, "400001": 1.3, "110001": 1.15}[pincode]

            for d in dates:
                date_str   = d.strftime("%Y-%m-%d")
                dow        = d.dayofweek
                month      = d.month

                # Seasonality
                seasonal   = 1.0 + 0.15 * np.sin(2 * np.pi * month / 12)
                # Weekend bump
                weekend    = 1.2 if dow >= 5 else 1.0
                # Festival bump
                festival   = 1.4 if date_str in FESTIVAL_DATES else 1.0
                # Weather effect (rainy = stay home, buy more)
                weather    = rng.choice(WEATHERS, p=[0.45, 0.3, 0.15, 0.1])
                weather_mod = {"Sunny": 1.0, "Cloudy": 0.95, "Rainy": 1.1, "Windy": 0.9}[weather]

                sales = int(
                    base * pin_mod * seasonal * weekend * festival * weather_mod
                    + rng.normal(0, base * 0.08)
                )
                sales = max(0, sales)

                records.append({
                    "date":    date_str,
                    "product": product,
                    "pincode": pincode,
                    "sales":   sales,
                    "price":   round(price * rng.uniform(0.95, 1.05), 1),
                    "weather": weather,
                    "holiday": "Yes" if date_str in FESTIVAL_DATES else "No",
                })

    return pd.DataFrame(records)


if __name__ == "__main__":
    os.makedirs("data/raw", exist_ok=True)
    df = generate()
    df.to_csv("data/raw/sales.csv", index=False)
    print(f"Generated {len(df):,} rows -> data/raw/sales.csv")
    print(f"Date range: {df['date'].min()} -> {df['date'].max()}")
    print(f"Products: {df['product'].nunique()},  Pincodes: {df['pincode'].nunique()}")
    print(df.head(10).to_string(index=False))
