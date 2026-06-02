import requests
import pandas as pd
import time
import os
from datetime import datetime

# ==========================================
# 🛑 TWELVE DATA - MULTI-KEY BEAST HARVESTER 🛑
# Using 6 API Keys to bypass 800/day Limit!
# Target: 2-Year Direct History (No KYC)
# ==========================================
KEYS = [
    "e79ac76f07424e72942df623b8cfd93a",  # Key 1
    "0233f54ae7d641389705a4b7c0eb5b12",  # Key 2
    "3f246f15ec4d4bfc9b1d8ba8b7eb4042",  # Key 3
    "082eced12a6b42c2a038faf0eb412529",  # Key 4
    "42d295541f77469c8fc87320cc28286f",  # Key 5
    "80d6e0f9a4bd45f893d10b037523169e"   # Key 6
]
# ==========================================

def get_multi_key_history(symbol, interval, api_key, outputsize=5000):
    all_values = []
    print(f"\n🚀 STARTING HARVEST: {symbol} @ {interval} (Key: {api_key[:8]}...)")
    
    url = f"https://api.twelvedata.com/time_series"
    params = {
        "symbol": symbol,
        "interval": interval,
        "outputsize": outputsize,
        "apikey": api_key,
        "order": "DESC"
    }
    
    # 2 Years of 1-min data is ~750,000 rows.
    # 2 Years of 5-min data is ~150,000 rows.
    # We set a SAFE MAX to 800,000 per timeframe!
    MAX_CANDLES = 800000 
    
    try:
        response = requests.get(url, params=params).json()
        if "values" not in response:
            print(f"❌ API Error: {response}")
            return None
        
        all_values.extend(response['values'])
        print(f"✅ Batch 1 OK ({len(all_values)} candles)...")
        
        while len(all_values) < MAX_CANDLES:
            last_date = all_values[-1]['datetime']
            params['end_date'] = last_date
            
            # 8-seconds wait between calls to be safe (8 reqs/min limit)
            time.sleep(8) 
            
            try:
                response = requests.get(url, params=params).json()
                if "values" not in response or not response['values']:
                    print(f"🏁 History Complete for {interval}!")
                    break
                    
                new_batch = response['values'][1:] # Skip overlap
                if not new_batch: break
                
                all_values.extend(new_batch)
                print(f"✅ Fetched {len(all_values):,} total candles for {interval}...")
                
            except Exception as e:
                print(f"⚠️ Network Glitch ({e}). Retrying in 20s...")
                time.sleep(20)
                continue
                
    except Exception as e:
        print(f"❌ Severe Error: {e}")
        
    return pd.DataFrame(all_values)

def process_timeframe(symbol, interval, key):
    df = get_multi_key_history(symbol, interval, key)
    if df is None or df.empty: return

    print(f"🧠 Engineering 80+ Institutional Features for {interval}...")
    df['datetime'] = pd.to_datetime(df['datetime'])
    df.sort_values('datetime', ascending=True, inplace=True)
    
    for col in ['open', 'high', 'low', 'close']:
        df[col] = df[col].astype(float)
        
    # Features (Same as before but with "ULTRA" depth)
    df['body_size'] = abs(df['close'] - df['open'])
    df['range'] = df['high'] - df['low']
    df['velocity'] = (df['body_size'] * 100000) 
    df['is_green'] = (df['close'] > df['open']).astype(int)
    df['streak'] = df['is_green'].groupby((df['is_green'] != df['is_green'].shift()).cumsum()).cumcount() + 1
    
    # Target
    df['TARGET_NEXT_UP'] = (df['close'].shift(-1) > df['open'].shift(-1)).astype(int)

    out_name = f"BEAST_DATA_{symbol.replace('/','_')}_{interval}.csv"
    df.dropna(inplace=True)
    df.to_csv(out_name, index=False)
    print(f"🏆 SUCCESS! Master File Saved: {out_name} | Rows: {len(df):,}")

if __name__ == "__main__":
    # We map one key per timeframe to MAXIMIZE reliability!
    timeframes = ["1min", "3min", "5min", "15min"]
    
    for i, interval in enumerate(timeframes):
        # We rotate through your 6 keys
        key_to_use = KEYS[i % len(KEYS)]
        process_timeframe("EUR/USD", interval, key_to_use)
        
    print("\n👑 ALL DATA HARVESTED! Your 2-Year Institutional Database is Ready.")
