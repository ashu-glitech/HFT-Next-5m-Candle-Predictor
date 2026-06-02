# ============================================================
# 🚀 LIVE GPU NEXT-CANDLE PREDICTION ENGINE
# Run this on Kaggle with GPU Accelerator ON
# ============================================================
# SETUP STEPS:
# 1. Go to kaggle.com -> Create New Notebook
# 2. Settings -> Accelerator -> GPU T4 x2
# 3. Upload "forex_ai_master_model.json" as a Kaggle Dataset
# 4. Paste this code and hit RUN ALL
# ============================================================

import pandas as pd
import numpy as np
import xgboost as xgb
import requests
import time
from datetime import datetime, timezone

# ── CONFIG ──────────────────────────────────────────────────
TWELVE_DATA_API_KEY = "YOUR_TWELVE_DATA_API_KEY"  # <-- Replace with your key
MODEL_PATH = "/kaggle/input/YOUR_DATASET_NAME/forex_ai_master_model.json"  # <-- Fix path
SYMBOL = "EUR/USD"
INTERVAL = "1min"
RUN_HOURS = 4  # How many hours to run

# ── LOAD MODEL ──────────────────────────────────────────────
print("Loading Neural Model into GPU Memory...")
model = xgb.XGBClassifier()
model.load_model(MODEL_PATH)
print("Model LIVE on Kaggle GPU!")

# ── FEATURE ENGINEERING ─────────────────────────────────────
def build_features(df, tf_id=1):
    df = df.copy()
    df['body_size'] = abs(df['close'] - df['open'])
    df['range'] = df['high'] - df['low']
    df['velocity'] = df['body_size'] * 100000
    df['tf_id'] = tf_id
    df['is_green'] = (df['close'] > df['open']).astype(int)
    df['streak'] = df['is_green'].groupby(
        (df['is_green'] != df['is_green'].shift()).cumsum()
    ).cumcount() + 1
    df['ema200'] = df['close'].ewm(span=200, adjust=False).mean()
    df['dist_ema200'] = df['close'] - df['ema200']
    return df.dropna()

# ── FETCH LIVE DATA ──────────────────────────────────────────
def fetch_live_candles(symbol="EUR/USD", interval="1min", outputsize=250):
    url = "https://api.twelvedata.com/time_series"
    params = {
        "symbol": symbol,
        "interval": interval,
        "outputsize": outputsize,
        "apikey": TWELVE_DATA_API_KEY
    }
    r = requests.get(url, params=params, timeout=15)
    data = r.json()
    if "values" not in data:
        print(f"API Error: {data}")
        return None
    df = pd.DataFrame(data["values"])
    df = df.rename(columns={"datetime": "datetime"})
    for col in ["open", "high", "low", "close"]:
        df[col] = df[col].astype(float)
    df['datetime'] = pd.to_datetime(df['datetime'])
    df = df.sort_values('datetime').reset_index(drop=True)
    return df

# ── PREDICTION LOOP ──────────────────────────────────────────
print(f"\n{'='*55}")
print(f"  LIVE NEXT-CANDLE PREDICTION ENGINE ACTIVE")
print(f"  Session Duration: {RUN_HOURS} Hours")
print(f"  Asset: {SYMBOL}")
print(f"{'='*55}\n")

start_time = time.time()
candle_count = 0

while True:
    elapsed = (time.time() - start_time) / 3600
    if elapsed >= RUN_HOURS:
        print(f"\nSession complete after {RUN_HOURS} hours.")
        break
    
    now = datetime.now(timezone.utc)
    candle_count += 1
    
    # Fetch live candles
    df = fetch_live_candles(SYMBOL, INTERVAL, 250)
    if df is None:
        time.sleep(10)
        continue
    
    # Build features
    df_feat = build_features(df)
    drop_cols = ['open', 'high', 'low', 'close', 'datetime']
    X_live = df_feat.drop(columns=[c for c in drop_cols if c in df_feat.columns]).tail(1)
    
    # Predict
    prob = model.predict_proba(X_live)[0]
    bear_prob = prob[0] * 100
    bull_prob = prob[1] * 100
    direction = "BULL  GREEN" if bull_prob > bear_prob else "BEAR  RED"
    confidence = max(bull_prob, bear_prob)
    
    # Last candle info
    last = df.iloc[-1]
    
    # Output
    print(f"[{now.strftime('%H:%M:%S')} UTC] Candle #{candle_count}")
    print(f"  Current Price : {last['close']:.5f}")
    print(f"  PREDICTION    : {direction}")
    print(f"  CONFIDENCE    : {confidence:.1f}%")
    if confidence >= 90:
        print(f"  *** HIGH CONFIDENCE SIGNAL - CONSIDER TRADE ***")
    print(f"  Bear/Bull     : {bear_prob:.1f}% / {bull_prob:.1f}%")
    print("-"*55)
    
    # Wait for next candle (60 seconds)
    time.sleep(60)
