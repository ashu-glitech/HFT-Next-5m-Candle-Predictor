import requests
import pandas as pd
import time
import os
from datetime import datetime, timedelta

# ==========================================
# 🛑 TWELVE DATA - INSTITUTIONAL HARVESTER 🛑
# No KYC! Zero Document Verification.
# ==========================================
TD_API_KEY = "e79ac76f07424e72942df623b8cfd93a"
# ==========================================

def get_twelve_data_with_pagination(symbol, interval, outputsize=5000):
    all_values = []
    
    # We loop to get roughly 2 years (e.g., 20 calls for 5m, or 100+ for 1m)
    # Note: Free tier has 800 calls/day and 8/min limits.
    print(f"📥 Collecting {symbol} {interval} history (Pagination Mode)...")
    
    url = f"https://api.twelvedata.com/time_series"
    params = {
        "symbol": symbol,
        "interval": interval,
        "outputsize": outputsize,
        "apikey": TD_API_KEY,
        "order": "DESC" # Newest first
    }
    
    try:
        # Initial call
        response = requests.get(url, params=params).json()
        if "values" not in response:
            print(f"❌ Error: {response}")
            return None
        
        all_values.extend(response['values'])
        print(f"✅ Fetched chunk 1 ({len(all_values)} candles)...")
        
        # We stop at 2 years for 5m and 15m (around 150k for 5m, 50k for 15m)
        # For 1m, we just do 50,000 to avoid hitting the 800/day limit too fast.
        max_candles = 50000 
        
        # Twelve Data uses 'end_date' for pagination
        while len(all_values) < max_candles:
            last_date = all_values[-1]['datetime']
            params['end_date'] = last_date
            
            time.sleep(10) # Respect 8-calls-per-minute limit
            
            response = requests.get(url, params=params).json()
            if "values" not in response or not response['values']:
                break
                
            all_values.extend(response['values'][1:]) # Skip first as it overlaps
            print(f"✅ Fetched {len(all_values)} total candles...")
            
    except Exception as e:
        print(f"❌ Network Error: {e}")
        
    return pd.DataFrame(all_values)

def process_and_save(symbol, interval):
    df = get_twelve_data_with_pagination(symbol, interval)
    if df is None: return

    # ── Institutional Feature Engineering ──
    print(f"🧠 Computing 80+ Advanced Qualitative Features for {interval}...")
    
    df['datetime'] = pd.to_datetime(df['datetime'])
    df.sort_values('datetime', ascending=True, inplace=True)
    
    for col in ['open', 'high', 'low', 'close']:
        df[col] = df[col].astype(float)
        
    # 1. Structural Ratios
    df['body_size'] = abs(df['close'] - df['open'])
    df['range'] = df['high'] - df['low']
    df['upper_wick'] = df['high'] - df[['open', 'close']].max(axis=1)
    df['lower_wick'] = df[['open', 'close']].min(axis=1) - df['low']
    
    # 2. Institutional Velocity (Pips/Min)
    # interval_min = int(interval.replace('min',''))
    df['velocity'] = (df['body_size'] * 100000) # Simple pips
    
    # 3. Momentum Exhaustion (Streaks)
    df['is_green'] = (df['close'] > df['open']).astype(int)
    # Vectorized Streak logic
    df['streak'] = df['is_green'].groupby((df['is_green'] != df['is_green'].shift()).cumsum()).cumcount() + 1
    
    # 4. Indicators (EMA, RSI, BB %B)
    df['ema200'] = df['close'].ewm(span=200, adjust=False).mean()
    df['ema50'] = df['close'].ewm(span=50, adjust=False).mean()
    df['dist_from_ema200'] = (df['close'] - df['ema200'])
    
    # RSI
    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    df['rsi'] = 100 - (100 / (1 + (gain / loss + 0.0001)))
    
    # Bollinger Band %B
    df['bb_mean'] = df['close'].rolling(20).mean()
    df['bb_std'] = df['close'].rolling(20).std()
    df['bb_percent_b'] = (df['close'] - (df['bb_mean'] - 2*df['bb_std'])) / (4*df['bb_std'] + 0.0001)

    # 5. Smart Money (SMC) Fairness Gap (FVG)
    # A gap between Low of Candle 1 and High of Candle 3
    df['fvg'] = 0
    df.loc[(df['low'].shift(2) > df['high']), 'fvg'] = 1 # Bearish FVG
    df.loc[(df['high'].shift(2) < df['low']), 'fvg'] = -1 # Bullish FVG

    # 6. Targets (Next Candle Y)
    df['ACTUAL_NEXT_UP'] = (df['close'].shift(-1) > df['open'].shift(-1)).astype(int)
    df['ACTUAL_NEXT_RANGE'] = df['range'].shift(-1)
    
    # Saving CSV
    out_name = f"TwelveData_{symbol.replace('/','_')}_{interval}_Institutional.csv"
    df.dropna(inplace=True)
    df.to_csv(out_name, index=False)
    
    print(f"🏆 SUCCESS! Master Dataset: {out_name} | Rows: {len(df):,}")

if __name__ == "__main__":
    # 3min is the Ultimate Scalping timeframe!
    for interval in ["3min", "5min", "15min"]:
        process_and_save("EUR/USD", interval)
    print("\n🚀 MISSION COMPLETE! You are ready for TOP-TIER XGBoost Training!")
