# Product Intelligence & Forecasting

A small Streamlit dashboard based on real Olist data. Use Python 3.11 (64-bit).

## Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The processed CSV is included, so no raw downloads are required. To regenerate it, run `python prepare.py "path/to/raw/csv/folder"` with the three original Olist files in that folder.

## Design

Delivered orders from January 2017 through August 2018 are grouped by purchase date. Payments are summed by order before joining; distinct purchasing customers use customer_unique_id. Daily order count is a transaction activity proxy. Payment volume in BRL is not net platform revenue.

14 past days predict the next day's three KPIs. LSTM uses 32 units; Transformer uses two attention heads, residual connections, normalization, feed-forward layers and a position feature. Both use MSE loss, Adam, 20 epochs and min-max normalization. First 80% train, last 20% test chronologically; compare one-day-ahead RMSE with previous-day predictions. Then retrain on full history for recursive future forecasts. Multi-day accuracy is not established by one-day RMSE.

Scenario sliders adjust forecast demand using assumed feature uplift and price elasticity. This is a simulation, not causal inference. No 35% accuracy claim is made. No actual feature releases or pricing experiments are recorded in the input used here.

Data preparation was executed and Python syntax checked; TensorFlow and Streamlit were not available in the build environment, so neural training and the UI have not been runtime-tested here.
