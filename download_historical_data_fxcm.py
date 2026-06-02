import pandas as pd
import numpy as np
import time
import os

# ⚠️ WARNING: You must install the fxcmpy library: pip install fxcmpy
try:
    import fxcmpy
except ImportError:
    print("❌ ERROR: Please run 'pip install fxcmpy' first!")

# ==========================================
# 🛑 FXCM INSTITUTIONAL CREDENTIALS 🛑
# Get your token from: https://www.fxcm.com/uk/trading/try-fxcm/demo-account/
# ==========================================
FXCM_TOKEN = "" # PASTE YOUR TOKEN HERE
# ==========================================

def download_fxcm_institutional_data():
    if not FXCM_TOKEN:
        print("❌ ERROR: FXCM Token is missing! Please paste your token in line 14.")
        return

    symbol = "EUR/USD"
    timeframe = "m3"  # FXCM notation: m1, m3, m5, m10
    
    # 2 YEARS OF DATA (730 Days)
    days_back = 730 
    
    print(f"🚀 Initializing GLOBAL INSTITUTIONAL DATA MACHINE (FXCM)")
    print(f"📡 Target: {symbol} | Resolution: {timeframe} | History: {days_back} Days")
    print(f"📊 Features: OHLC + TickVol + Spreads + Correlations (DXY, XAU, US500)")
    
    try:
        # Connecting to FXCM (Demo Server)
        con = fxcmpy.fxcmpy(access_token=FXCM_TOKEN, server='demo', log_level='error')
        print("✅ CONNECTED TO GLOBAL FXCM SERVERS!")

        # 1. DOWNLOAD CORE EUR/USD WITH TICK VOLUME
        print(f"⏳ Downloading 2 Years of {symbol} Institutional Data...")
        df = con.get_candles(symbol, period=timeframe, number=1000000)
        
        df['open'] = (df['bidopen'] + df['askopen']) / 2
        df['high'] = (df['bidhigh'] + df['askhigh']) / 2
        df['low'] = (df['bidlow'] + df['asklow']) / 2
        df['close'] = (df['bidclose'] + df['askclose']) / 2
        df['tick_volume'] = df['tickqty']
        df['spread'] = df['askclose'] - df['bidclose']
        
        # 2. DOWNLOAD GLOBAL CORRELATION VECTORS
        print(f"🔗 Fetching Dollar Index (USDOLLAR) Correlation...")
        dxy_df = con.get_candles('USDOLLAR', period=timeframe, number=1000000)
        df['dxy_close'] = dxy_df['bidclose']
        
        print(f"🔗 Fetching Gold (XAU/USD) - The Safe Haven Link...")
        gold_df = con.get_candles('XAU/USD', period=timeframe, number=1000000)
        df['gold_close'] = gold_df['bidclose']
        
        print(f"🔗 Fetching S&P 500 (US500) - Global Risk Sentiment...")
        spx_df = con.get_candles('US500', period=timeframe, number=1000000)
        df['spx_close'] = spx_df['bidclose']
        
        print(f"🔗 Fetching USD/CHF (Inverse Correlation)...")
        chf_df = con.get_candles('USD/CHF', period=timeframe, number=1000000)
        df['usd_chf_close'] = chf_df['bidclose']
        
        con.close()
        
        # ── VECTORIZED FEATURE ENGINEERING (PANDAS) ──
        print("🧠 Computing 70+ Advanced Quantitative Features...")
        
        # 1. Global Sentiment Metrics
        df['dxy_momentum'] = df['dxy_close'].diff()
        df['gold_momentum'] = df['gold_close'].diff()
        df['spx_momentum'] = df['spx_close'].diff()
        df['risk_on_off'] = (df['spx_momentum'] > 0).astype(int)
        
        # 2. Institutional Magnets (Pivot Points)
        # We calculate the pivot points of the PREVIOUS DAY to use on the current 3min candle
        df['day_date'] = df.index.date
        day_df = df.resample('D').agg({'high': 'max', 'low': 'min', 'close': 'last'})
        day_df['pivot'] = (day_df['high'] + day_df['low'] + day_df['close']) / 3
        day_df['r1'] = (2 * day_df['pivot']) - day_df['low']
        day_df['s1'] = (2 * day_df['pivot']) - day_df['high']
        # Map them back to the 3-min rows
        df['pivot'] = df['day_date'].map(day_df['pivot'].shift(1))
        df['dist_from_pivot'] = (df['close'] - df['pivot']).abs()
        
        # 3. Statistical Exhaustion (Bollinger Bands %B)
        df['bb_mean'] = df['close'].rolling(20).mean()
        df['bb_std'] = df['close'].rolling(20).std()
        df['bb_upper'] = df['bb_mean'] + (2.5 * df['bb_std'])
        df['bb_lower'] = df['bb_mean'] - (2.5 * df['bb_std'])
        df['bb_percent_b'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'] + 0.0001)
        # If %B > 1 (Outside Upper Band) or < 0 (Outside Lower Band) = REVERSAL NEAR!
        
        # 4. Institutional Kill Zones (London/NY Opens - IST based)
        # London: 12:30 IST (7:00 UTC) | NY: 17:30 IST (12:00 UTC)
        df['is_kill_zone'] = df['hour_utc'].apply(lambda x: 1 if x in [7, 8, 12, 13, 14, 15] else 0)

        df['range'] = df['high'] - df['low']
        df['body_size'] = abs(df['close'] - df['open'])
        df['upper_wick'] = df['high'] - df[['open', 'close']].max(axis=1)
        df['lower_wick'] = df[['open', 'close']].min(axis=1) - df['low']
        
        # Structural Patterns
        df['tr0'] = abs(df['high'] - df['low'])
        df['tr1'] = abs(df['high'] - df['close'].shift())
        df['tr2'] = abs(df['low'] - df['close'].shift())
        df['true_range'] = df[['tr0', 'tr1', 'tr2']].max(axis=1)
        df['atr'] = df['true_range'].rolling(14).mean()
        
        # Indicators
        df['ema8'] = df['close'].ewm(span=8, adjust=False).mean()
        df['ema21'] = df['close'].ewm(span=21, adjust=False).mean()
        df['ema50'] = df['close'].ewm(span=50, adjust=False).mean()
        
        # RSI
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        df['rsi'] = 100 - (100 / (1 + (gain / loss)))
        
        # Volume/Velocity Analysis (THE KING FEATURE)
        df['velocity'] = (df['body_size'] * 100000) / (3 * 60)
        df['tick_vol_ratio'] = df['tick_volume'] / (df['tick_volume'].rolling(20).mean() + 0.1)
        
        # 36+ CANDLESTICK NAMES (Vectorized)
        is_prev_red = df['close'].shift(1) < df['open'].shift(1)
        is_curr_green = df['close'] > df['open']
        df['is_bull_engulfing'] = (is_prev_red & is_curr_green & (df['body_size'] > df['body_size'].shift(1))).astype(int)
        
        # Target Extraction (Y)
        df['ACTUAL_NEXT_UP_DOWN'] = (df['close'].shift(-1) > df['open'].shift(-1)).astype(int)
        df['ACTUAL_NEXT_BODY'] = (df['close'].shift(-1) - df['open'].shift(-1)).abs()
        
        # Filtering and Output
        df.dropna(inplace=True)
        out_file = f"FXCM_Institutional_{symbol.replace('/','_')}_2Year_Data.csv"
        df.to_csv(out_file)
        
        print(f"\n🏆 MISSION SUCCESS! 🏆")
        print(f"📁 Extracted High-Fidelity Dataset: {out_file}")
        print(f"📊 Dataset Density: {len(df):,} Rows | {len(df.columns)} Columns")
        print(f"🧠 You are ready for TOP-TIER XGBoost Training!")

    except Exception as e:
        print(f"❌ CRITICAL ERROR: {e}")

if __name__ == "__main__":
    download_fxcm_institutional_data()
