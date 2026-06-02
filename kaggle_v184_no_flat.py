import pandas as pd
import numpy as np
from xgboost import XGBClassifier, XGBRegressor
from sklearn.utils.class_weight import compute_sample_weight
import os, time, gc

# ── CONFIG (V184 PURE SHORT DUMP SPECIALIST - NO FLAT) ────────────────────────
EXPLOSION_PIPS    = 3.0  # We want a clean spike of at least 3.0 pips
ELITE_THRESHOLD   = 0.57
NEWS_SPREAD_RATIO = 2.5
TARGET_TF         = '5min'

# ── TICK PHYSICS FEATURE EXTRACTOR ────────────────────────────────────────────
def load_tick_physics_data(file_paths):
    X_all, Yc_all, Yr_all, T_all = [], [], [], []

    for path in file_paths:
        t0 = time.time()
        print(f"   ⏳ Extracting Tick Physics DNA: {os.path.basename(path)}...", flush=True)
        df = pd.read_csv(path)

        df['dt']     = pd.to_datetime(df['datetime'], format='%Y-%m-%d %H:%M:%S.%f', errors='coerce')
        df = df.dropna(subset=['dt']).copy()
        df['mid']    = (pd.to_numeric(df['ask']) + pd.to_numeric(df['bid'])) / 2
        df['v1']     = df['mid'].diff().fillna(0) * 100000
        df['vol']    = pd.to_numeric(df['ask_vol']) + pd.to_numeric(df['bid_vol'])
        df['ofi']    = pd.to_numeric(df['bid_vol']) - pd.to_numeric(df['ask_vol'])
        df['spread'] = (pd.to_numeric(df['ask']) - pd.to_numeric(df['bid'])) * 100000
        df = df.sort_values('dt').reset_index(drop=True)

        # ── 🔱 V177 RAM SAVER: COMPRESS TO 1-SECOND BINS FIRST ────────────────
        df = df.set_index('dt').sort_index()
        
        df_1s = pd.DataFrame()
        df_1s['ticks']  = df['mid'].resample('1s').count()
        df_1s['vol']    = df['vol'].resample('1s').sum().fillna(0)
        df_1s['ofi']    = df['ofi'].resample('1s').sum().fillna(0)
        df_1s['v1_abs'] = df['v1'].abs().resample('1s').sum().fillna(0)
        df_1s['v1_sum'] = df['v1'].resample('1s').sum().fillna(0)
        df_1s['ticks_5m'] = df_1s['ticks'].rolling(300).sum().fillna(0)
        df_1s['mid']    = df['mid'].resample('1s').last().ffill()
        df_1s['spread'] = df['spread'].resample('1s').mean().ffill()
        
        del df  # Free up raw tick memory immediately!
        gc.collect()  # Force RAM cleanup to stop Kaggle OOM crash
        
        # 🌊 Section 1: Fluid Physics (Navier-Stokes)
        df_1s['viscosity']       = df_1s['v1_abs'].rolling(60).sum() / (np.log1p(df_1s['vol'].rolling(60).sum()) + 1e-6)
        df_1s['hydraulic_press'] = df_1s['ofi'].rolling(60).sum() / (df_1s['v1_sum'].rolling(60).std() + 1e-6)
        mid_ma300                = df_1s['mid'].rolling(300).mean()
        mid_std300               = df_1s['mid'].rolling(300).std()
        df_1s['market_tension']  = (df_1s['mid'] - mid_ma300) / (mid_std300 + 1e-6)
        df_1s['ghost_alpha']     = df_1s['vol'].rolling(60).sum() / (df_1s['v1_abs'].rolling(60).sum() + 0.001)

        # 🧲 Section 2: Digital Twin (Liquidity Simulation)
        roll_high = df_1s['mid'].rolling(300).max()
        roll_low  = df_1s['mid'].rolling(300).min()
        df_1s['liquidity_magnet']= (df_1s['mid'] - roll_low) / (roll_high - roll_low + 1e-6)
        df_1s['contrarian_trap'] = df_1s['ofi'].rolling(60).sum() / (df_1s['v1_abs'].rolling(60).sum() + 0.001)

        # 🟢 Section 3 & 4: Velocity, Acceleration & Jerk
        df_1s['vel_15s']   = df_1s['v1_sum'].rolling(15).sum()
        df_1s['vel_60s']   = df_1s['v1_sum'].rolling(60).sum()
        df_1s['accel_15s'] = df_1s['vel_15s'] - df_1s['vel_15s'].shift(15)
        df_1s['jerk_15s']  = df_1s['accel_15s'] - df_1s['accel_15s'].shift(15)
        df_1s['shock_mag'] = df_1s['jerk_15s'].abs().rolling(60).max()

        # ⚙️ Section 5: Order Flow Micro-Structure
        bid_vol = (df_1s['vol'] + df_1s['ofi']) / 2
        ask_vol = (df_1s['vol'] - df_1s['ofi']) / 2
        df_1s['buy_sell_skew']      = ask_vol.rolling(60).sum() / (bid_vol.rolling(60).sum() + 1e-6)
        df_1s['amihud_illiquidity'] = df_1s['v1_abs'].rolling(60).sum() / (df_1s['vol'].rolling(60).sum() + 1e-6)
        df_1s['vpin_300s']          = df_1s['ofi'].rolling(300).sum().abs() / (df_1s['vol'].rolling(300).sum() + 1e-6)

        # 🧪 Section 6: Quantum Entropy & Persistence
        R_300 = df_1s['mid'].rolling(300).max() - df_1s['mid'].rolling(300).min()
        df_1s['hurst_proxy'] = np.log1p(R_300) / np.log(300)

        # 🌊 Section 7: Sin-Wave Harmonics
        df_1s['secs']          = df_1s.index.minute * 60 + df_1s.index.second
        df_1s['time_to_close'] = 300 - (df_1s['secs'] % 300)
        df_1s['sin_h1']        = np.sin(df_1s['time_to_close'] * (2 * np.pi / 300))
        df_1s['cos_h1']        = np.cos(df_1s['time_to_close'] * (2 * np.pi / 300))

        # Basic Speed / Tick Counts (The Pure Ratta)
        df_1s['ticks_5s']   = df_1s['ticks'].rolling(5).sum()
        df_1s['ticks_10s']  = df_1s['ticks'].rolling(10).sum()
        df_1s['ticks_15s']  = df_1s['ticks'].rolling(15).sum()
        df_1s['ticks_30s']  = df_1s['ticks'].rolling(30).sum()
        df_1s['ticks_1m']   = df_1s['ticks'].rolling(60).sum()

        df_1s['speed_1m']     = df_1s['ticks_1m'] / (df_1s['ticks_5m'] / 5 + 1e-6)
        df_1s['speed_15s']    = df_1s['ticks_15s'] / (df_1s['ticks_1m'] / 4 + 1e-6)
        df_1s['speed_5s']     = df_1s['ticks_5s'] / (df_1s['ticks_15s'] / 3 + 1e-6)
        
        df_1s['spread_ratio'] = df_1s['spread'] / (df_1s['spread'].rolling(1000).mean() + 1e-6)

        # ── Session Features ──────────────────────────────────────────────────
        df_1s['hour']    = df_1s.index.hour
        df_1s['session'] = 0
        df_1s.loc[(df_1s['hour'] >= 8)  & (df_1s['hour'] < 16), 'session'] = 1  
        df_1s.loc[(df_1s['hour'] >= 13) & (df_1s['hour'] < 21), 'session'] = 2  
        df_1s.loc[(df_1s['hour'] >= 13) & (df_1s['hour'] < 16), 'session'] = 3

        # ── 🔱 V182: 1-MINUTE CONTINUOUS SCANNER (The 80% Setup) ────────────────
        df_1s['next_60s_high'] = df_1s['mid'].rolling(60).max().shift(-60)
        df_1s['next_60s_low']  = df_1s['mid'].rolling(60).min().shift(-60)

        # Scan the market every 1 Minute
        df_snap = df_1s.resample('1min').last().dropna()
        
        # ── 🔱 V183: THE 300-TICK HFT FILTER (USER IDEA) ────────────────
        df_snap = df_snap[df_snap['ticks_5m'] >= 300].copy()

        # 📈 Sequence Memory (Pichli 3 candles ka trend!)
        df_snap['body_lag1'] = (df_snap['mid'] - df_snap['mid'].shift(1)) * 100000
        df_snap['body_lag2'] = (df_snap['mid'].shift(1) - df_snap['mid'].shift(2)) * 100000
        df_snap['body_lag3'] = (df_snap['mid'].shift(2) - df_snap['mid'].shift(3)) * 100000

        # Find the MAXIMUM spikes (Wicks) in the immediate NEXT 60 SECONDS
        df_snap['max_up'] = (df_snap['next_60s_high'] - df_snap['mid']) * 100000
        df_snap['max_dn'] = (df_snap['mid'] - df_snap['next_60s_low']) * 100000

        # ── 🔱 V184 PURE SHORT SPECIALIST (Strict 60-Second DUMP Logic) ──
        df_snap['tc'] = 0
        df_snap.loc[(df_snap['max_dn'] > EXPLOSION_PIPS) & (df_snap['max_dn'] > df_snap['max_up'] * 1.5), 'tc'] = 1
        
        # Regression Target: EXACT Max Dump Pips in next 60s (NO FLAT ZEROING!)
        df_snap['tr'] = df_snap['max_dn']

        df_snap = df_snap.dropna()

        features = [
            'body_lag1', 'body_lag2', 'body_lag3',  # 🚀 TREND MEMORY
            'ticks_5s', 'ticks_10s', 'ticks_15s', 'ticks_30s', 'ticks_1m', 'ticks_5m',
            'speed_5s', 'speed_15s', 'speed_1m',
            'viscosity', 'hydraulic_press', 'market_tension', 'ghost_alpha',
            'liquidity_magnet', 'contrarian_trap', 'vel_15s', 'vel_60s', 
            'accel_15s', 'jerk_15s', 'shock_mag', 'buy_sell_skew', 
            'amihud_illiquidity', 'vpin_300s', 'hurst_proxy',
            'sin_h1', 'cos_h1', 'spread_ratio', 'session'
        ]

        X_all.append(df_snap[features].astype(np.float32).values)
        Yc_all.append(df_snap['tc'].astype(np.int8).values)
        Yr_all.append(df_snap['tr'].astype(np.float32).values)
        T_all.append(df_snap.index.astype(str).values)
        print(f"      ✅ {len(df_snap):,} 1M Scans | {len(features)} micro-physics features | {time.time()-t0:.1f}s", flush=True)

    return (np.vstack(X_all), np.concatenate(Yc_all),
            np.concatenate(Yr_all), np.concatenate(T_all))

# ── MAIN PIPELINE ──────────────────────────────────────────────────────────────
def run_pipeline():
    use_gpu = False
    try:
        import torch; use_gpu = torch.cuda.is_available()
    except: pass
    device = 'cuda' if use_gpu else 'cpu'

    print(f"🔱 SNIPER-V184 | PURE SHORT (DUMP) HFT SPECIALIST (NO FLAT)", flush=True)
    print(f"   (Trains ONLY on 300+ tick DOWN liquidations - Shows EXACT 60s Dump Pips)", flush=True)

    csvs = sorted([os.path.join(r, f)
                   for r, _, files in os.walk('/kaggle/input')
                   for f in files if f.endswith('.csv')])
    if len(csvs) < 2: return print("❌ Not enough CSV files!")

    train_csvs = csvs[:-1]; test_csvs = [csvs[-1]]
    print(f"⚡ MASTER MODE: Train={len(train_csvs)} | Test={len(test_csvs)}", flush=True)

    X_tr, Yc_tr, Yr_tr, _    = load_tick_physics_data(train_csvs)
    X_ex, Yc_ex, Yr_ex, T_ex = load_tick_physics_data(test_csvs)

    dump_cnt = (Yc_tr==1).sum(); no_dump = (Yc_tr==0).sum()
    print(f"\n📊 REAL Training 1M Scans: {len(X_tr):,} | DUMP={dump_cnt:,} | NO_DUMP={no_dump:,}")
    print(f"   Test 1M Scans: {len(X_ex):,}", flush=True)

    w_cls = compute_sample_weight('balanced', Yc_tr)

    print(f"\n🚀 Training Micro-Physics Classifier (2500 trees)...", flush=True)
    mc = XGBClassifier(max_depth=10, n_estimators=2500, learning_rate=0.01,
                       subsample=0.8, colsample_bytree=0.8, min_child_weight=2,
                       max_bin=512, tree_method='hist', device=device, n_jobs=4,
                       objective='binary:logistic', random_state=42)
    mc.fit(
        X_tr, Yc_tr, 
        sample_weight=w_cls,
        eval_set=[(X_tr, Yc_tr), (X_ex, Yc_ex)],
        verbose=500
    )

    print(f"\n🚀 Training Body Magnitude Predictor...", flush=True)
    mr = XGBRegressor(max_depth=10, n_estimators=2500, learning_rate=0.01,
                      subsample=0.8, colsample_bytree=0.8, min_child_weight=2,
                      max_bin=512, tree_method='hist', device=device, n_jobs=4,
                      objective='reg:squarederror', random_state=42)
    mr.fit(
        X_tr, Yr_tr,
        sample_weight=w_cls,
        eval_set=[(X_tr, Yr_tr), (X_ex, Yr_ex)],
        verbose=500
    )

    print(f"\n⚡ Generating Wick/Spike Forecasts...", flush=True)
    p_cls = mc.predict_proba(X_ex)
    p_reg = mr.predict(X_ex)

    print(f"\n🏆 HFT WICK SCALPER VERDICT (>{int(ELITE_THRESHOLD*100)}% Confidence)")
    print(f"{'─'*145}")
    print(f" {'Signal Time':<20} | {'Dir':<8} | {'Conf':<7} | {'Pred Spike':<10} | {'Real Spike':<11} | {'Session':<10} | {'✔️'}")
    print(f"{'─'*145}")

    hits=0; total=0; dn_s=0
    sessions = {0:'Asian', 1:'London', 2:'NY', 3:'Overlap'}

    for i in range(len(Yc_ex)):
        max_p = p_cls[i][1]  # Probability of DUMP (Class 1)
        if max_p < ELITE_THRESHOLD:
            continue
        # 🔱 Hard News Filter: Skip if spread abnormally high (FOMC/NFP protection)
        spread_ratio_val = X_ex[i][29]  # spread_ratio is at index 29
        if spread_ratio_val > NEWS_SPREAD_RATIO:
            continue
        
        ai   = 1  # We ONLY predict DOWN / DUMP!
        ok   = (Yc_ex[i] == 1)
        total += 1
        if ok: hits += 1
        dn_s += 1  # All trades are DOWN!

        dir_str  = "⬇️ DUMP "
        real_pip = Yr_ex[i]  # Yr_ex is EXACT max dump pips in next 60s (NO FLAT!)
        real_str = f"{-real_pip:+.1f}p"  # Negative because it's a dump
        pred_pip = -p_reg[i]
        sess_idx = int(X_ex[i][-1]) if int(X_ex[i][-1]) in sessions else 0

        if total % 30 == 0:
            print(f" {T_ex[i][:19]:<20} | {dir_str:<8} | {max_p*100:5.1f}% | {pred_pip:+9.1f}p | {real_str:<11} | {sessions[sess_idx]:<10} | {'✅' if ok else '❌'}")

    print(f"{'─'*145}")
    acc = hits/total*100 if total > 0 else 0
    print(f"\n🎯 HFT WICK ACCURACY (Immediate Spike) : {acc:.1f}%")
    print(f"📊 Signals: {total}  |  ✅ Wins: {hits}  |  ❌ Losses: {total-hits}")
    print(f"⬇️  DOWN: {dn_s}  |  Trades/Day ≈ {total/18:.0f}")

if __name__ == "__main__":
    run_pipeline()
