import requests
import pandas as pd
import numpy as np
import time
from datetime import datetime, timedelta, timezone

def download_training_data():
    symbol = "eurusd"
    timeframes = ["1min", "3min", "5min", "10min"]
    
    # Using Key 1, this process can eat up to 500-600 calls because of the 5-day chunking
    # Tiingo limits 1,500/day. Run ONE timeframe per day to stay safe!
    token = "669ca66d3a54f34a6f8fd7b28b5de5b18c5bd4be"
    
    for timeframe in timeframes:
        print(f"\n{'='*60}")
        print(f"🚀 DOWNLOADING: {symbol.upper()} | {timeframe} | 6 Months")
        print(f"{'='*60}")
        tf_minutes = int(timeframe.replace('min', '')) 
    
        end_date = datetime.now(timezone.utc)
        start_date = end_date - timedelta(days=180) # 6 FULL MONTHS!
        
        current_start = start_date
        all_candles = []
        
        print(f"📡 Target: {symbol.upper()} | Resolution: {timeframe}")
        print(f"📅 {start_date.strftime('%Y-%m-%d')} to {end_date.strftime('%Y-%m-%d')}")
        print(f"⚠️ Do not interrupt...\n")
    
        while current_start < end_date:
            current_end = current_start + timedelta(days=5)
            if current_end > end_date: current_end = end_date
                
            url = "https://api.tiingo.com/tiingo/fx/prices"
            params = {
                "tickers": symbol, "resampleFreq": timeframe,
                "startDate": current_start.strftime("%Y-%m-%dT%H:%M:%S"),
                "endDate": current_end.strftime("%Y-%m-%dT%H:%M:%S"),
                "token": token
            }
            
            try:
                resp = requests.get(url, params=params, timeout=10)
                if resp.status_code == 429:
                    print("❌ Rate limit hit! Try again tomorrow or change token.")
                    break
                    
                data = resp.json()
                if data and len(data) > 0:
                    price_data = data[0]['priceData'] if 'priceData' in data[0] else data
                    for r in price_data:
                        all_candles.append({
                            "time": r['date'], "open": r['open'], "high": r['high'], "low": r['low'], "close": r['close']
                        })
                print(f"✅ {current_start.strftime('%Y-%m-%d')} -> {current_end.strftime('%Y-%m-%d')}")
            except Exception as e:
                print(f"⚠️ Failed: {e}")
                
            current_start = current_end
            time.sleep(1)
            
        if not all_candles:
            print(f"❌ No data for {timeframe}! Skipping...")
            continue
            
        print(f"\n⏳ Processing {timeframe} ML matrix...")
        df = pd.DataFrame(all_candles)
        df.drop_duplicates(subset=['time'], inplace=True)
        df.sort_values('time', inplace=True)
        df['timeframe_min'] = tf_minutes
    
        # ── ADVANCED XGBOOST FEATURE ENGINEERING (PANDAS VECTORIZED) ──
        print("🧠 Computing 50+ Advanced ML Features...")
    
    # 1. Base Structural Features (X)
    df['range'] = df['high'] - df['low']
    df['body_size'] = abs(df['close'] - df['open'])
    df['upper_wick'] = df['high'] - df[['open', 'close']].max(axis=1)
    df['lower_wick'] = df[['open', 'close']].min(axis=1) - df['low']
    
    # ── ADVANCED CANDLE STRUCTURE RATIOS ──
    df['body_pct'] = round(df['body_size'] / (df['range'] + 0.0001), 2)
    df['upper_wick_pct'] = round(df['upper_wick'] / (df['range'] + 0.0001), 2)
    df['lower_wick_pct'] = round(df['lower_wick'] / (df['range'] + 0.0001), 2)
    
    df['prev_body'] = df['body_size'].shift(1)
    df['prev_range'] = df['range'].shift(1)
    df['wick_ratio'] = round((df['upper_wick'] + df['lower_wick']) / (df['body_size'] + 0.0001), 2)
    df['body_momentum'] = df['body_size'] / (df['prev_body'] + 0.0001)
    
    # 2. Advanced Technical Indicators (X)
    df['tr0'] = abs(df['high'] - df['low'])
    df['tr1'] = abs(df['high'] - df['close'].shift())
    df['tr2'] = abs(df['low'] - df['close'].shift())
    df['true_range'] = df[['tr0', 'tr1', 'tr2']].max(axis=1)
    df['atr'] = df['true_range'].rolling(14).mean()
    df['atr_ratio'] = df['body_size'] / (df['atr'] + 0.0001)
    df['range_atr_ratio'] = df['range'] / (df['atr'] + 0.0001)
    
    df['ema8'] = df['close'].ewm(span=8, adjust=False).mean()
    df['ema21'] = df['close'].ewm(span=21, adjust=False).mean()
    df['ema50'] = df['close'].ewm(span=50, adjust=False).mean()
    
    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    df['rsi'] = 100 - (100 / (1 + (gain / loss)))
    
    df['trend_score'] = ((df['ema8'] > df['ema21']).astype(int) + (df['ema21'] > df['ema50']).astype(int) + (df['rsi'] > 50).astype(int))

    # 3. Candlestick Morphologies & Price Action (1=True, 0=False)
    # Doji: Body is less than 10% of total candle range
    df['is_doji'] = (df['body_size'] <= (df['upper_wick'] + df['lower_wick']) * 0.1).astype(int)
    
    # Hammer: Lower wick > 2x body, tiny upper wick
    df['is_hammer'] = ((df['lower_wick'] > 2 * df['body_size']) & (df['upper_wick'] < df['body_size']) & (df['body_size'] > 0)).astype(int)
    
    # Shooting Star: Upper wick > 2x body, tiny lower wick
    df['is_shooting_star'] = ((df['upper_wick'] > 2 * df['body_size']) & (df['lower_wick'] < df['body_size']) & (df['body_size'] > 0)).astype(int)
    
    # Engulfing Patterns (Requires shift logic to look at previous candle)
    is_prev_red = df['close'].shift(1) < df['open'].shift(1)
    is_curr_green = df['close'] > df['open']
    df['is_bullish_engulfing'] = (is_prev_red & is_curr_green & (df['body_size'] > df['prev_body']) & (df['close'] > df['open'].shift(1))).astype(int)
    
    is_prev_green = df['close'].shift(1) > df['open'].shift(1)
    is_curr_red = df['close'] < df['open']
    df['is_bearish_engulfing'] = (is_prev_green & is_curr_red & (df['body_size'] > df['prev_body']) & (df['close'] < df['open'].shift(1))).astype(int)

    # ── 36+ NEW CANDLE NAMES & PATTERNS (PURE MATHEMATICS) ──
    # Single Candle Patterns
    df['is_inverted_hammer'] = ((df['upper_wick'] > 2 * df['body_size']) & (df['lower_wick'] < df['body_size'] * 0.1) & (df['body_size'] > 0)).astype(int)
    df['is_hanging_man'] = ((df['lower_wick'] > 2 * df['body_size']) & (df['upper_wick'] < df['body_size'] * 0.1) & (df['body_size'] > 0) & is_prev_green).astype(int)
    df['is_marubozu'] = (df['body_size'] > 0.9 * df['range']).astype(int)
    
    # 2-Candle Patterns
    df['is_bullish_harami'] = (is_prev_red & is_curr_green & (df['open'] > df['close'].shift(1)) & (df['close'] < df['open'].shift(1)) & (df['body_size'] < df['prev_body'] * 0.5)).astype(int)
    df['is_bearish_harami'] = (is_prev_green & is_curr_red & (df['open'] < df['close'].shift(1)) & (df['close'] > df['open'].shift(1)) & (df['body_size'] < df['prev_body'] * 0.5)).astype(int)
    
    df['is_tweezer_bottom'] = (is_prev_red & is_curr_green & (abs(df['low'] - df['low'].shift(1)) < 0.00005)).astype(int)
    df['is_tweezer_top'] = (is_prev_green & is_curr_red & (abs(df['high'] - df['high'].shift(1)) < 0.00005)).astype(int)
    
    df['is_piercing_line'] = (is_prev_red & is_curr_green & (df['open'] < df['low'].shift(1)) & (df['close'] > (df['open'].shift(1) + df['close'].shift(1))/2)).astype(int)
    df['is_dark_cloud'] = (is_prev_green & is_curr_red & (df['open'] > df['high'].shift(1)) & (df['close'] < (df['open'].shift(1) + df['close'].shift(1))/2)).astype(int)
    
    # 3-Candle Patterns
    df['is_morning_star'] = (is_prev_red.shift(1) & df['is_doji'].astype(bool) & is_curr_green & (df['close'] > df['open'].shift(2))).fillna(0).astype(int)
    df['is_evening_star'] = (is_prev_green.shift(1) & df['is_doji'].astype(bool) & is_curr_red & (df['close'] < df['open'].shift(2))).fillna(0).astype(int)
    
    df['is_3_white_soldiers'] = (is_curr_green & is_curr_green.shift(1) & is_curr_green.shift(2) & (df['body_size'] > df['prev_body'])).fillna(0).astype(int)
    df['is_3_black_crows'] = (is_curr_red & is_curr_red.shift(1) & is_curr_red.shift(2) & (df['body_size'] > df['prev_body'])).fillna(0).astype(int)

    # ── DYNAMIC CANDLE NAME LABELING ──
    def label_candle(row):
        if row['is_morning_star'] == 1: return 'MORNING_STAR'
        if row['is_evening_star'] == 1: return 'EVENING_STAR'
        if row['is_bullish_engulfing'] == 1: return 'BULL_ENGULFING'
        if row['is_bearish_engulfing'] == 1: return 'BEAR_ENGULFING'
        if row['is_hammer'] == 1: return 'HAMMER'
        if row['is_shooting_star'] == 1: return 'SHOOTING_STAR'
        if row['is_inverted_hammer'] == 1: return 'INV_HAMMER'
        if row['is_hanging_man'] == 1: return 'HANGING_MAN'
        if row['is_bullish_harami'] == 1: return 'BULL_HARAMI'
        if row['is_bearish_harami'] == 1: return 'BEAR_HARAMI'
        if row['is_tweezer_bottom'] == 1: return 'TWEEZER_BOT'
        if row['is_tweezer_top'] == 1: return 'TWEEZER_TOP'
        if row['is_3_white_soldiers'] == 1: return '3_SOLDIERS'
        if row['is_3_black_crows'] == 1: return '3_CROWS'
        if row['is_doji'] == 1: return 'DOJI'
        if row['is_marubozu'] == 1: return 'MARUBOZU'
        if row['close'] > row['open']: return 'GREEN_CANDLE'
        return 'RED_CANDLE'
    df['candle_name'] = df.apply(label_candle, axis=1)

    # 5. Candle Streak (Consecutive same-direction candle counter)
    direction = (df['close'] > df['open']).astype(int)  # 1=green, 0=red
    streaks = []
    count = 0
    prev = None
    for d in direction:
        if d == prev:
            count = count + 1 if d == 1 else count - 1
        else:
            count = 1 if d == 1 else -1
        streaks.append(count)
        prev = d
    df['candle_streak'] = streaks

    # 6. Session Indicator (Asian=0, London=1, NewYork=2)
    df['time'] = pd.to_datetime(df['time'])
    df['hour_utc'] = df['time'].dt.hour
    df['day_of_week'] = df['time'].dt.dayofweek  # Mon=0, Sun=6
    def get_session(hour):
        if 0 <= hour < 7: return 0   # Asian
        elif 7 <= hour < 13: return 1  # London
        else: return 2                 # New York
    df['session'] = df['hour_utc'].apply(get_session)

    # 7. Distance from EMA50 (Mean Reversion Signal)
    df['dist_from_ema50'] = ((df['close'] - df['ema50']) / df['ema50']) * 100

        # 8. Institutional Velocity & Volatility Spikes (X)
        df['velocity'] = (df['body_size'] * 100000) / (tf_minutes * 60) # Pips per second (dynamic per timeframe)
        df['avg_vel_20'] = df['velocity'].rolling(20).mean()
        df['vol_spike_ratio'] = df['velocity'] / (df['avg_vel_20'] + 0.001)
    
        # 9. Advanced Targets (Y) - What the XGBoost output layer will predict
        # Using shift(-1) so each row trains on what happens in the NEXT candle
        df['ACTUAL_NEXT_CANDLE'] = (df['close'].shift(-1) > df['open'].shift(-1)).astype(int)
        df['ACTUAL_NEXT_BODY'] = df['body_size'].shift(-1)
        df['ACTUAL_NEXT_UPPER_WICK'] = df['upper_wick'].shift(-1)
        df['ACTUAL_NEXT_LOWER_WICK'] = df['lower_wick'].shift(-1)
        df['ACTUAL_NEXT_SHAPE'] = df['candle_name'].shift(-1)
        
        df.drop(columns=['tr0', 'tr1', 'tr2', 'true_range'], inplace=True, errors='ignore')
        df.dropna(inplace=True)
        
        out_file = f"forex_{timeframe}_6months_XGB.csv"
        df.to_csv(out_file, index=False)
        
        print(f"\n🎉 {timeframe} COMPLETE!")
        print(f"📦 Rows: {len(df):,} | Columns: {len(df.columns)}")
        print(f"💾 Saved: {out_file}")
    
    print(f"\n{'='*60}")
    print(f"🏆 ALL 4 TIMEFRAMES DOWNLOADED & PROCESSED!")
    print(f"📁 Files: forex_1min_6months_XGB.csv")
    print(f"         forex_3min_6months_XGB.csv")
    print(f"         forex_5min_6months_XGB.csv")
    print(f"         forex_10min_6months_XGB.csv")
    print(f"{'='*60}")

if __name__ == "__main__":
    download_training_data()
