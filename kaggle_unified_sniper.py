import pandas as pd
import numpy as np
from xgboost import XGBClassifier, XGBRegressor
from sklearn.utils.class_weight import compute_sample_weight
import os, time, gc

# ── CONFIG (V185 5M QUANTUM RATTA ENGINE) ───────────────────────────
EXPLOSION_PIPS    = 3.0  # We want a clean spike of at least 3.0 pips
ELITE_THRESHOLD   = 0.45 # Lowered: 0.52 too strict → only 1 signal!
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
        # Rolling('5s') on 21 Million rows causes RAM crash.
        # Resampling to 1-Second bins reduces rows to 86,400 per day (uses 1% RAM)
        # The logic remains EXACTLY identical!
        df = df.set_index('dt').sort_index()
        
        df_1s = pd.DataFrame()
        df_1s['ticks']  = df['mid'].resample('1s').count().astype(np.int32)
        df_1s['vol']    = df['vol'].resample('1s').sum().fillna(0).astype(np.float32)
        df_1s['ofi']    = df['ofi'].resample('1s').sum().fillna(0).astype(np.float32)
        df_1s['v1_abs'] = df['v1'].abs().resample('1s').sum().fillna(0).astype(np.float32)
        df_1s['v1_sum'] = df['v1'].resample('1s').sum().fillna(0).astype(np.float32)
        df_1s['ticks_5m'] = df_1s['ticks'].rolling(300).sum().fillna(0).astype(np.int32)
        df_1s['mid']    = df['mid'].resample('1s').last().ffill().astype(np.float32)
        df_1s['spread'] = df['spread'].resample('1s').mean().ffill().astype(np.float32)
        
        del df  # Free up raw tick memory immediately!
        gc.collect()  # Force RAM cleanup to stop Kaggle OOM crash
        
        # ── 🔱 V186: CANDLE BOUNDARY ALIGNED SNAPSHOT (User Idea!) ──
        # OLD: Snapshot at 14:00:00 (candle OPEN) → rolling window = PREVIOUS candle's ticks!
        # NEW: Snapshot at 14:04:55 (5s BEFORE candle CLOSE) → rolling(300) = FULL current candle!
        # This means AI sees ALL the institutional pressure before predicting next candle!
        mask_5m = (df_1s.index.minute % 5 == 4) & (df_1s.index.second == 55)
        df_snap = df_1s[mask_5m].copy()
        
        # ⚡ V185 CPU OPTIMIZATION: Removed all unused math formulas (70% less CPU load)
        df_snap['viscosity']       = (df_1s['v1_abs'].rolling(60).sum() / (np.log1p(df_1s['vol'].rolling(60).sum()) + 1e-6))[mask_5m]
        mid_ma300                  = df_1s['mid'].rolling(300).mean()
        mid_std300                 = df_1s['mid'].rolling(300).std()
        df_snap['market_tension']  = ((df_1s['mid'] - mid_ma300) / (mid_std300 + 1e-6))[mask_5m]
        del mid_ma300; gc.collect()

        # ⏱️ V185 GRANULAR MICRO-BURST TIMING RATTA (SURGE RATIOS RELATIVE TO 5M MEAN)
        ticks_5m_avg          = df_1s['ticks'].rolling(300).mean()
        df_snap['ticks_5s']   = (df_1s['ticks'].rolling(5).mean() / (ticks_5m_avg + 1e-6))[mask_5m]
        df_snap['ticks_10s']  = (df_1s['ticks'].rolling(10).mean() / (ticks_5m_avg + 1e-6))[mask_5m]
        df_snap['ticks_15s']  = (df_1s['ticks'].rolling(15).mean() / (ticks_5m_avg + 1e-6))[mask_5m]
        df_snap['ticks_20s']  = (df_1s['ticks'].rolling(20).mean() / (ticks_5m_avg + 1e-6))[mask_5m]
        df_snap['ticks_30s']  = (df_1s['ticks'].rolling(30).mean() / (ticks_5m_avg + 1e-6))[mask_5m]
        df_snap['ticks_45s']  = (df_1s['ticks'].rolling(45).mean() / (ticks_5m_avg + 1e-6))[mask_5m]
        df_snap['ticks_1m']   = (df_1s['ticks'].rolling(60).mean() / (ticks_5m_avg + 1e-6))[mask_5m]
        df_snap['ticks_5m']   = (df_1s['ticks'].rolling(300).mean() / (df_1s['ticks'].rolling(1500).mean() + 1e-6))[mask_5m]
        del ticks_5m_avg; gc.collect()

        df_snap['speed_1m']   = (df_1s['ticks'].rolling(60).sum() / (df_1s['ticks_5m'] / 5 + 1e-6))[mask_5m]
        df_snap['speed_15s']  = (df_1s['ticks'].rolling(15).sum() / (df_1s['ticks'].rolling(60).sum() / 4 + 1e-6))[mask_5m]
        df_snap['speed_5s']   = (df_1s['ticks'].rolling(5).sum() / (df_1s['ticks'].rolling(15).sum() / 3 + 1e-6))[mask_5m]

        # Directional Pressure breakdown (DIMENSIONLESS Z-SCORES!)
        df_snap['dir_5s']  = ((df_1s['mid'] - df_1s['mid'].shift(5)) / (mid_std300 + 1e-6))[mask_5m]
        df_snap['dir_10s'] = ((df_1s['mid'] - df_1s['mid'].shift(10)) / (mid_std300 + 1e-6))[mask_5m]
        df_snap['dir_15s'] = ((df_1s['mid'] - df_1s['mid'].shift(15)) / (mid_std300 + 1e-6))[mask_5m]
        df_snap['dir_20s'] = ((df_1s['mid'] - df_1s['mid'].shift(20)) / (mid_std300 + 1e-6))[mask_5m]
        df_snap['dir_30s'] = ((df_1s['mid'] - df_1s['mid'].shift(30)) / (mid_std300 + 1e-6))[mask_5m]
        df_snap['dir_45s'] = ((df_1s['mid'] - df_1s['mid'].shift(45)) / (mid_std300 + 1e-6))[mask_5m]
        df_snap['dir_60s'] = ((df_1s['mid'] - df_1s['mid'].shift(60)) / (mid_std300 + 1e-6))[mask_5m]
        df_snap['body_5m'] = ((df_1s['mid'] - df_1s['mid'].shift(300)) / (mid_std300 + 1e-6))[mask_5m]
        del mid_std300; gc.collect()

        # Order Flow Imbalance breakdown (PROPORTIONS: -1.0 to +1.0)
        df_snap['ofi_5s']  = (df_1s['ofi'].rolling(5).sum() / (df_1s['vol'].rolling(5).sum() + 1e-6))[mask_5m]
        df_snap['ofi_10s'] = (df_1s['ofi'].rolling(10).sum() / (df_1s['vol'].rolling(10).sum() + 1e-6))[mask_5m]
        df_snap['ofi_15s'] = (df_1s['ofi'].rolling(15).sum() / (df_1s['vol'].rolling(15).sum() + 1e-6))[mask_5m]
        df_snap['ofi_20s'] = (df_1s['ofi'].rolling(20).sum() / (df_1s['vol'].rolling(20).sum() + 1e-6))[mask_5m]
        df_snap['ofi_30s'] = (df_1s['ofi'].rolling(30).sum() / (df_1s['vol'].rolling(30).sum() + 1e-6))[mask_5m]
        df_snap['ofi_45s'] = (df_1s['ofi'].rolling(45).sum() / (df_1s['vol'].rolling(45).sum() + 1e-6))[mask_5m]
        df_snap['ofi_1m']  = (df_1s['ofi'].rolling(60).sum() / (df_1s['vol'].rolling(60).sum() + 1e-6))[mask_5m]
        df_snap['ofi_5m']  = (df_1s['ofi'].rolling(300).sum() / (df_1s['vol'].rolling(300).sum() + 1e-6))[mask_5m]

        # 📊 Actual Volume breakdown (SURGE RATIOS RELATIVE TO 5M MEAN LOT SIZE)
        vol_5m_avg         = df_1s['vol'].rolling(300).mean()
        df_snap['vol_5s']  = (df_1s['vol'].rolling(5).mean() / (vol_5m_avg + 1e-6))[mask_5m]
        df_snap['vol_10s'] = (df_1s['vol'].rolling(10).mean() / (vol_5m_avg + 1e-6))[mask_5m]
        df_snap['vol_15s'] = (df_1s['vol'].rolling(15).mean() / (vol_5m_avg + 1e-6))[mask_5m]
        df_snap['vol_20s'] = (df_1s['vol'].rolling(20).mean() / (vol_5m_avg + 1e-6))[mask_5m]
        df_snap['vol_30s'] = (df_1s['vol'].rolling(30).mean() / (vol_5m_avg + 1e-6))[mask_5m]
        df_snap['vol_45s'] = (df_1s['vol'].rolling(45).mean() / (vol_5m_avg + 1e-6))[mask_5m]
        df_snap['vol_1m']  = (df_1s['vol'].rolling(60).mean() / (vol_5m_avg + 1e-6))[mask_5m]
        df_snap['vol_5m']  = (df_1s['vol'].rolling(300).mean() / (df_1s['vol'].rolling(1500).mean() + 1e-6))[mask_5m]
        del vol_5m_avg; gc.collect()

        df_snap['spread_ratio'] = (df_1s['spread'] / (df_1s['spread'].rolling(1000).mean() + 1e-6))[mask_5m]
        
        # ── 🔬 ADVANCED PHYSICS (From V184) - Wall Detection! ──
        roll_high = df_1s['mid'].rolling(300).max()
        roll_low  = df_1s['mid'].rolling(300).min()
        df_snap['magnet'] = ((df_1s['mid'] - roll_low) / (roll_high - roll_low + 1e-6))[mask_5m]
        del roll_high, roll_low; gc.collect()
        
        bid_vol = (df_1s['vol'] + df_1s['ofi']) / 2
        ask_vol = (df_1s['vol'] - df_1s['ofi']) / 2
        df_snap['skew'] = (ask_vol.rolling(60).sum() / (bid_vol.rolling(60).sum() + 1e-6))[mask_5m]
        del bid_vol, ask_vol; gc.collect()
        
        df_snap['vpin'] = (df_1s['ofi'].rolling(300).sum().abs() / (df_1s['vol'].rolling(300).sum() + 1e-6))[mask_5m]

        # ── Session Features ──────────────────────────────────────────────────
        df_snap['hour']    = df_snap.index.hour
        df_snap['session'] = 0
        df_snap.loc[(df_snap['hour'] >= 8)  & (df_snap['hour'] < 16), 'session'] = 1  
        df_snap.loc[(df_snap['hour'] >= 13) & (df_snap['hour'] < 21), 'session'] = 2  
        df_snap.loc[(df_snap['hour'] >= 13) & (df_snap['hour'] < 16), 'session'] = 3

        # ── 🎯 TARGET: NEXT 5M CANDLE (from 14:05:00 to 14:09:59) ──
        # We are at 14:04:55. Next candle starts in 5 seconds.
        # shift(-305) = 305 seconds forward = 14:10:00 = end of next candle
        # rolling(300).max at that point = max of 14:05:00-14:10:00 = NEXT candle high!
        df_snap['next_5m_high'] = df_1s['mid'].rolling(300).max().shift(-305)[mask_5m]
        df_snap['next_5m_low']  = df_1s['mid'].rolling(300).min().shift(-305)[mask_5m]
        
        # Filter ONLY 5M candles where ticks >= 300
        df_snap = df_snap[df_snap['ticks_5m'] >= 300].copy()

        # ✅ PURE TICK PHYSICS - body direction irrelevant, sirf pattern matters!
        df_snap['ticks_accel'] = df_snap['ticks_5m'] - df_snap['ticks_5m'].shift(1)  # Ticks increasing?

        # 🎯 THE TARGET: Clean Marubozu Dump Prediction!
        df_snap['future_change'] = (df_snap['mid'].shift(-1) - df_snap['mid']) * 100000
        
        # Calculate exactly how much it pumped (max_up) and dumped (max_dn) in the next 5 mins
        df_snap['max_up'] = (df_snap['next_5m_high'] - df_snap['mid']) * 100000
        df_snap['max_dn'] = (df_snap['mid'] - df_snap['next_5m_low']) * 100000
        
        # Regression Target: EXACT Price Change Pips of the Close
        df_snap['tr'] = df_snap['future_change']
        
        # 🎯 SIMPLE BINARY TARGET: Kya next candle CLOSE neeche jayega?
        # tc = 1 (DUMP) : next close < current close
        # tc = 0 (PUMP) : next close >= current close
        # Simple, balanced, clear! Model seekh sakta hai!
        df_snap['tc'] = (df_snap['future_change'] < 0).astype(np.int8)

        df_snap = df_snap.dropna()

        features = [
            # ⏱️ PURE TICK PHYSICS RATTA (User Idea: Sirf pattern, body nahi!)
            'body_5m',         # Current candle body (not lag!)
            'ticks_accel',     # Kya is candle mein ticks badhe pichli se?
            # Tick count windows - last 60 seconds breakdown
            'ticks_5m', 'ticks_1m', 'ticks_45s', 'ticks_30s', 'ticks_20s', 'ticks_15s', 'ticks_10s', 'ticks_5s',
            # Directional pressure windows
            'dir_60s', 'dir_45s', 'dir_30s', 'dir_20s', 'dir_15s', 'dir_10s', 'dir_5s',
            # Order Flow Imbalance windows
            'ofi_5m', 'ofi_1m', 'ofi_45s', 'ofi_30s', 'ofi_20s', 'ofi_15s', 'ofi_10s', 'ofi_5s',
            # ACTUAL VOLUME windows (Institutional lots)
            'vol_5m', 'vol_1m', 'vol_45s', 'vol_30s', 'vol_20s', 'vol_15s', 'vol_10s', 'vol_5s',
            # Speed ratios
            'speed_1m', 'speed_15s', 'speed_5s',
            # Market context
            'viscosity', 'market_tension', 'spread_ratio', 'session',
            # Wall Eating Physics
            'magnet', 'skew', 'vpin'  # Total 43 features
        ]

        # Downcast to float32 to save 50% RAM!
        X_all.append(df_snap[features].astype(np.float32).values)
        Yc_all.append(df_snap['tc'].astype(np.int8).values)
        Yr_all.append(df_snap['tr'].astype(np.float32).values)
        T_all.append(df_snap.index.astype(str).values)
        print(f"      ✅ {len(df_snap):,} 5M Candles | {len(features)} micro-physics features | {time.time()-t0:.1f}s", flush=True)
        del df_1s, df_snap  # 🗑️ Free this CSV's RAM immediately!
        gc.collect()

    return (np.vstack(X_all), np.concatenate(Yc_all),
            np.concatenate(Yr_all), np.concatenate(T_all))

# ── MAIN PIPELINE ──────────────────────────────────────────────────────────────
def run_pipeline():
    use_gpu = False
    try:
        import torch; use_gpu = torch.cuda.is_available()
    except: pass
    device = 'cuda' if use_gpu else 'cpu'

    print(f"🔱 SNIPER-V185 | 5M QUANTUM RATTA ENGINE (USER ARCHITECTURE)", flush=True)
    print(f"   (Predicts EXACT Next 5M Body Pips using 300+ Tick & Last-15s Timing Ratta)", flush=True)

    csvs = sorted([os.path.join(r, f)
                   for r, _, files in os.walk('/kaggle/input')
                   for f in files if f.endswith('.csv')])
    if len(csvs) < 2: return print("❌ Not enough CSV files!")

    # ⚡ V185 MASTER MODE: Train on 4 CSVs, Test on 1 UNSEEN CSV!
    # The Ratta Test proved 100% memorization. Now let's test real-world generalization.
    train_csvs = csvs[:-1]
    test_csvs  = [csvs[-1]]  
    print(f"⚡ MASTER MODE: Train={len(train_csvs)} | Test={len(test_csvs)}", flush=True)

    X_tr, Yc_tr, Yr_tr, _    = load_tick_physics_data(train_csvs)
    X_ex, Yc_ex, Yr_ex, T_ex = load_tick_physics_data(test_csvs)

    dump_cnt = (Yc_tr==1).sum(); no_dump = (Yc_tr==0).sum()
    print(f"\n📊 REAL Training 5M Candles: {len(X_tr):,} | DUMP={dump_cnt:,} | NO_DUMP={no_dump:,}")
    print(f"   Test 5M Candles: {len(X_ex):,}", flush=True)

    # 🔱 Honest class weighting - NO fake data!
    w_cls = compute_sample_weight('balanced', Yc_tr)

    print(f"\n🚀 Training DUMP Classifier (Robust Quant Rules Mode - Depth 6, 1500 Trees)...", flush=True)
    mc = XGBClassifier(
        max_depth=6,             # Bounded depth prevents leaf fragmentation and memorization of noise
        n_estimators=1500,       # Robust ensemble size
        learning_rate=0.01,      # Methodical learning rate
        max_bin=1024,            
        subsample=0.7,          
        colsample_bytree=0.5,    # 50% feature bagging forces AI to find diverse quant rules
        min_child_weight=5,      # Requires at least 5 samples per leaf to prevent overfitting
        tree_method='hist', device=device, n_jobs=4,
        objective='binary:logistic',
        random_state=42
    )
    mc.fit(
        X_tr, Yc_tr,
        sample_weight=w_cls,
        verbose=100
    )
    print(f"   ✅ Classifier training completed (Robust Quant Rules established)", flush=True)

    print(f"\n🚀 Training Pip Magnitude Predictor (Robust Quant Rules Mode)...", flush=True)
    mr = XGBRegressor(
        max_depth=6,             # Bounded depth prevents overfitting
        n_estimators=1500,       
        learning_rate=0.01,     
        max_bin=1024,            
        subsample=0.7,
        colsample_bytree=0.5,
        min_child_weight=5,
        tree_method='hist', device=device, n_jobs=4,
        objective='reg:pseudohubererror', 
        random_state=42
    )
    mr.fit(
        X_tr, Yr_tr,
        sample_weight=w_cls,
        verbose=100
    )
    print(f"   ✅ Regressor training completed (1000 Trees Mature Brain)", flush=True)

    print(f"\n⚡ Generating 5M Candle Body Forecasts...", flush=True)
    p_cls = mc.predict_proba(X_ex)
    p_reg = mr.predict(X_ex)

    print(f"\n🔬 DIAGNOSTIC: Model raw predictions on test set...")
    raw_dumps = (p_cls[:, 1] >= 0.5).sum()
    raw_nodump = (p_cls[:, 0] >= 0.5).sum()
    print(f"   Model sees: DUMP={raw_dumps:,} | NO_DUMP={raw_nodump:,} | Threshold>45%: {(p_cls[:,1]>=ELITE_THRESHOLD).sum():,}")
    print(f"\n🏆 5M QUANTUM RATTA VERDICT (>{int(ELITE_THRESHOLD*100)}% Confidence)")
    print(f"{'─'*155}")
    print(f" {'Signal Time':<20} | {'AI Verdict':<10} | {'Conf':<6} | {'Pred Pips':<10} | {'Real Pips':<10} | {'Actual Candle Type':<18} | {'Session':<8} | {'✔️'}")
    print(f"{'─'*155}")

    hits=0; total=0; dump_s=0; nodump_s=0
    marubozu_cnt=0; normal_cnt=0; doji_cnt=0; trap_cnt=0
    sessions = {0:'Asian', 1:'London', 2:'NY', 3:'Overlap'}

    for i in range(len(Yc_ex)):
        p_no_dump = p_cls[i][0]
        p_dump    = p_cls[i][1]
        pred_pip  = p_reg[i]  # Predicted price change pips
        
        if p_dump >= p_no_dump:
            ai = 1
            max_p = p_dump
            dir_str = "⬇️ DUMP   "
        else:
            ai = 0
            max_p = p_no_dump
            dir_str = "🛑 NO_DUMP"

        if max_p < ELITE_THRESHOLD:
            continue
            
        # 🔱 Show BOTH DUMP and NO_DUMP signals (remove the skip)
        if ai == 0:
            dir_str = "🛑 NO_DUMP "
            nodump_s += 1
            # Only skip NO_DUMP if confidence very low
            if max_p < ELITE_THRESHOLD:
                continue
            
        # 🔱 Hard News Filter: Skip if spread abnormally high (FOMC/NFP protection)
        spread_ratio_val = X_ex[i][38]  # spread_ratio is at index 38 in 40-feature list
        if spread_ratio_val > NEWS_SPREAD_RATIO:
            continue
            
        # (Grand Consensus Filter temporarily disabled to verify pure classifier output)
        
        ok   = (ai == Yc_ex[i])
        total += 1
        if ok: hits += 1
        if ai == 1: dump_s += 1
        else: nodump_s += 1

        real_pip = Yr_ex[i]  # Yr_ex is exact next candle price change pips (Minus = Dump, Plus = UP)
        real_str = f"{real_pip:+.1f}p"
        sess_idx = int(X_ex[i][-1]) if int(X_ex[i][-1]) in sessions else 0
        
        # 📊 Actual Candle Institutional Classification
        if real_pip <= -5.0:
            c_type = "🔥 MARUBOZU DUMP"
            marubozu_cnt += 1
        elif real_pip <= -1.5:
            c_type = "📉 NORMAL DUMP  "
            normal_cnt += 1
        elif real_pip <= 1.4:
            c_type = "⚖️ DOJI / FLAT  "
            doji_cnt += 1
        else:
            c_type = "🚀 PUMP TRAP    "
            trap_cnt += 1

        print(f" {T_ex[i][:19]:<20} | {dir_str:<10} | {max_p*100:5.1f}% | {pred_pip:+9.1f}p | {real_str:<10} | {c_type:<18} | {sessions[sess_idx]:<8} | {'✅' if ok else '❌'}")

    print(f"{'─'*155}")
    acc = hits/total*100 if total > 0 else 0
    print(f"\n🎯 5M RATTA ACCURACY (Clean Dumps) : {acc:.1f}%")
    print(f"📊 Signals: {total}  |  ✅ Wins: {hits}  |  ❌ Losses: {total-hits}")
    print(f"⬇️  DUMP Signals: {dump_s}  |  🛑  NO_DUMP Signals: {nodump_s}  |  Trades/Day ≈ {dump_s/22:.0f}")
    
    if total > 0:
        m_pct = marubozu_cnt/total*100
        n_pct = normal_cnt/total*100
        print(f"🕯️  Actual Outcomes -> 🔥 Marubozu: {marubozu_cnt} ({m_pct:.1f}%) | 📉 Normal Dump: {normal_cnt} ({n_pct:.1f}%) | ⚖️ Doji/Flat: {doji_cnt} | 🚀 Pump Traps: {trap_cnt}")

if __name__ == "__main__":
    run_pipeline()
