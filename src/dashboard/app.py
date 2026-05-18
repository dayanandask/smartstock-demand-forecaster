"""
src/dashboard/app.py
--------------------
Streamlit dashboard for store managers to view demand forecasts.

Features:
    - Forecast chart per product + pincode
    - Overstocking / understocking alerts
    - Predict button (calls FastAPI)
    - Historical vs predicted comparison

Usage:
    streamlit run src/dashboard/app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import requests
import json
import os
from datetime import date, timedelta

st.set_page_config(
    page_title="SmartStock AI",
    page_icon="📦",
    layout="wide",
)

API_URL = os.getenv("API_URL", "http://localhost:8000")

PRODUCTS  = ["Milk", "Rice", "Chips", "Soft drinks", "Bread", "Eggs", "Vegetables", "Fruits"]
PINCODES  = ["560001", "560034", "560068", "400001", "110001"]
WEATHERS  = ["Sunny", "Cloudy", "Rainy", "Windy"]

# --------------- Header ---------------

st.title("📦 SmartStock AI")
st.caption("Hyperlocal Retail Demand Forecasting Platform — Predict product demand by pin-code to optimise inventory decisions")

# --------------- Sidebar ---------------

st.sidebar.header("Forecast Settings")
selected_product = st.sidebar.selectbox("Product", PRODUCTS)
selected_pincode = st.sidebar.selectbox("Pin-code", PINCODES)
selected_weather = st.sidebar.selectbox("Tomorrow's weather", WEATHERS)
forecast_days    = st.sidebar.slider("Forecast horizon (days)", 7, 30, 14)
current_stock    = st.sidebar.number_input("Current stock (units)", min_value=0, value=200, step=10)

# --------------- Simulated historical data ---------------

def simulate_history(product: str, pincode: str, days: int = 60) -> pd.DataFrame:
    np.random.seed(hash(product + pincode) % 1000)
    base = {"Milk": 120, "Rice": 80, "Chips": 200, "Soft drinks": 160,
            "Bread": 100, "Eggs": 90, "Vegetables": 130, "Fruits": 75}.get(product, 100)

    dates = pd.date_range(end=date.today(), periods=days, freq="D")
    trend = np.linspace(0, base * 0.1, days)
    weekly = base * 0.2 * np.sin(2 * np.pi * np.arange(days) / 7)
    noise  = np.random.normal(0, base * 0.08, days)
    sales  = np.clip(base + trend + weekly + noise, 0, None).astype(int)

    return pd.DataFrame({"date": dates, "sales": sales})


def get_forecast(product, pincode, weather, days):
    """Call FastAPI to get forecasts for the next N days."""
    forecasts = []
    today = date.today()
    headers = {"X-API-Key": os.getenv("API_KEY", "smartstock_secret_key_2026")}

    for i in range(1, days + 1):
        forecast_date = today + timedelta(days=i)
        payload = {
            "product":      product,
            "pincode":      pincode,
            "date":         forecast_date.isoformat(),
            "weather":      weather,
            "sales_lag_7d": None,
        }
        try:
            r = requests.post(f"{API_URL}/predict", json=payload, headers=headers, timeout=3)
            if r.status_code == 200:
                data = r.json()
                forecasts.append({
                    "date":         pd.to_datetime(data["date"]),
                    "predicted":    data["predicted_sales"],
                    "ci_low":       data["confidence_low"],
                    "ci_high":      data["confidence_high"],
                    "is_festival":  data["is_festival_period"],
                })
        except Exception:
            # API offline — generate dummy forecast
            base = {"Milk": 120, "Rice": 80, "Chips": 200}.get(product, 110)
            pred = int(base * (1 + 0.05 * i + np.random.normal(0, 0.05)))
            forecasts.append({
                "date":        pd.to_datetime(forecast_date),
                "predicted":   pred,
                "ci_low":      int(pred * 0.85),
                "ci_high":     int(pred * 1.15),
                "is_festival": False,
            })

    return pd.DataFrame(forecasts)


# --------------- Load data ---------------

hist_df = simulate_history(selected_product, selected_pincode)
with st.spinner("Fetching forecast..."):
    fore_df = get_forecast(selected_product, selected_pincode, selected_weather, forecast_days)

# --------------- KPI Cards ---------------

total_forecasted = fore_df["predicted"].sum()
avg_daily        = fore_df["predicted"].mean()
max_day_demand   = fore_df["predicted"].max()
stock_days_left  = int(current_stock / avg_daily) if avg_daily > 0 else 0
stock_gap        = total_forecasted - current_stock

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total forecasted demand", f"{int(total_forecasted):,} units", f"{forecast_days}-day window")
col2.metric("Avg daily demand",        f"{int(avg_daily)} units/day")
col3.metric("Current stock lasts",     f"{stock_days_left} days",
            delta=f"{'Reorder now!' if stock_days_left < 5 else 'Sufficient'}", delta_color="inverse")
col4.metric("Stock gap",               f"{int(abs(stock_gap))} units",
            delta="Overstock" if stock_gap < 0 else "Shortfall", delta_color="inverse" if stock_gap > 0 else "normal")

st.divider()

# --------------- Main Chart ---------------

st.subheader(f"📈 {selected_product} — Historical Sales & Forecast ({selected_pincode})")

fig = go.Figure()

# Historical line
fig.add_trace(go.Scatter(
    x=hist_df["date"], y=hist_df["sales"],
    name="Historical sales",
    line=dict(color="#378ADD", width=1.5),
    mode="lines",
))

# Confidence band
fig.add_trace(go.Scatter(
    x=pd.concat([fore_df["date"], fore_df["date"][::-1]]),
    y=pd.concat([fore_df["ci_high"], fore_df["ci_low"][::-1]]),
    fill="toself",
    fillcolor="rgba(210, 100, 50, 0.12)",
    line=dict(color="rgba(0,0,0,0)"),
    name="80% confidence interval",
    showlegend=True,
))

# Forecast line
fig.add_trace(go.Scatter(
    x=fore_df["date"], y=fore_df["predicted"],
    name="Forecast",
    line=dict(color="#D85A30", width=2, dash="dot"),
    mode="lines+markers",
    marker=dict(size=5),
))

# Festival markers
festivals = fore_df[fore_df["is_festival"] == True]
if not festivals.empty:
    fig.add_trace(go.Scatter(
        x=festivals["date"], y=festivals["predicted"],
        name="Festival day",
        mode="markers",
        marker=dict(symbol="star", size=12, color="#EF9F27"),
    ))

# Current stock line
fig.add_hline(
    y=current_stock / forecast_days,
    line_dash="dash", line_color="#639922",
    annotation_text=f"Daily stock budget: {int(current_stock/forecast_days)} units",
    annotation_position="bottom right",
)

fig.update_layout(
    height=380,
    margin=dict(l=0, r=0, t=20, b=0),
    hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
    xaxis_title=None,
    yaxis_title="Units",
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
)
st.plotly_chart(fig, use_container_width=True)

# --------------- Forecast Table ---------------

col_left, col_right = st.columns([2, 1])

with col_left:
    st.subheader("📋 Day-by-day forecast")
    display_df = fore_df.copy()
    display_df["date"]       = display_df["date"].dt.strftime("%a %b %d")
    display_df["confidence"] = display_df.apply(lambda r: f"{r.ci_low} – {r.ci_high}", axis=1)
    display_df["festival"]   = display_df["is_festival"].map({True: "⭐ Festival", False: ""})
    display_df = display_df[["date", "predicted", "confidence", "festival"]].rename(columns={
        "date": "Date", "predicted": "Predicted units",
        "confidence": "80% CI", "festival": "Note",
    })
    st.dataframe(display_df, hide_index=True, use_container_width=True)

with col_right:
    st.subheader("⚠️ Inventory Alerts")

    alerts = []
    if stock_gap > 0:
        alerts.append(("🔴 Shortfall", f"You need {int(stock_gap)} more units for the next {forecast_days} days."))
    elif stock_gap < -current_stock * 0.3:
        alerts.append(("🟡 Overstock", f"You have {int(-stock_gap)} units more than needed. Consider promotions."))
    else:
        alerts.append(("🟢 Balanced", "Stock levels look good for the forecast window."))

    if not festivals.empty:
        alerts.append(("⭐ Festival ahead", f"{len(festivals)} festival day(s) in the forecast — demand may spike."))

    if avg_daily > hist_df["sales"].mean() * 1.15:
        alerts.append(("📈 Demand rising", "Forecasted demand is 15%+ above historical average."))

    for title, msg in alerts:
        st.info(f"**{title}**\n\n{msg}")

# --------------- Product comparison ---------------

st.divider()
st.subheader(f"🔍 All products — {forecast_days}-day demand forecast @ {selected_pincode}")

comparison_data = []
for product in PRODUCTS:
    h = simulate_history(product, selected_pincode, 30)
    historical_avg = h["sales"].mean()
    f_df = get_forecast(product, selected_pincode, selected_weather, 7)
    forecasted_avg = f_df["predicted"].mean()
    comparison_data.append({
        "Product":       product,
        "Historical avg": int(historical_avg),
        "Forecasted avg": int(forecasted_avg),
        "Change %":      round((forecasted_avg - historical_avg) / max(historical_avg, 1) * 100, 1),
    })

comp_df = pd.DataFrame(comparison_data)
fig2 = px.bar(
    comp_df.melt(id_vars="Product", value_vars=["Historical avg", "Forecasted avg"]),
    x="Product", y="value", color="variable", barmode="group",
    color_discrete_map={"Historical avg": "#B5D4F4", "Forecasted avg": "#D85A30"},
    labels={"value": "Avg daily units", "variable": ""},
    height=280,
)
fig2.update_layout(
    margin=dict(l=0, r=0, t=10, b=0),
    plot_bgcolor="rgba(0,0,0,0)",
    paper_bgcolor="rgba(0,0,0,0)",
    legend=dict(orientation="h", yanchor="bottom", y=1.01),
)
st.plotly_chart(fig2, use_container_width=True)

st.caption("Data shown is simulated when API is offline. Connect to `http://localhost:8000` for live predictions.")
