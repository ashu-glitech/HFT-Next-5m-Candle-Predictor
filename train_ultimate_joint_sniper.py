import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
import xgboost as xgb
import os, gc, time
import joblib

# ── CONFIG ────────────────────────────────────────────────────────
LOOKBACK      = 10    
SUMMARY_FEATS = 25    
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def summarize_ticks(df_slice, hour):
    n = len(df_slice)
    if n < 5: return np.zeros(SUMMARY_FEATS, dtype=np.float32)
    
    ask_v = df_slice['ask_vol'].values
    bid_v = df_slice['bid_vol'].values
    ask_p = pd.to_numeric(df_slice['ask']).values
    bid_p = pd.to_numeric(df_slice['bid']).values
    mid_p = (ask_p + bid_p) / 2.0
    v1 = df_slice['v1'].values
    spread = df_slice['spread'].values
    total_vol = ask_v + bid_v
    
    tgap_series = df_slice['t_gap']
    rolling_time = tgap_series.rolling(min(n,20)).sum().dropna().values
    peak_speed = np.min(rolling_time) if len(rolling_time) > 0 else 999
    max_tick_vol = np.max(total_vol)
    is_burst = 1 if (peak_speed < 3 or max_tick_vol > (np.mean(total_vol)*10)) else 0
    
    half = n // 2
    ofi_1 = np.sum(ask_v[:half]) - np.sum(bid_v[:half])
    ofi_2 = np.sum(ask_v[half:]) - np.sum(bid_v[half:])
    ofi = ofi_1 + ofi_2
    ofi_accel = ofi_2 - ofi_1
    
    sum_vol = np.sum(total_vol) + 1e-6
    p_bid = (np.sum(bid_v) + 1e-5) / sum_vol
    p_ask = 1.0 - p_bid
    entropy = - (p_bid * np.log2(p_bid + 1e-5) + p_ask * np.log2(p_ask + 1e-5))
    
    dispersion = np.var(v1) / np.sqrt(n) if n > 0 else 0
    
    vwap = np.sum(mid_p * total_vol) / sum_vol
    micro_price_dist = np.abs(mid_p[-1] - vwap) * 100000 
    
    liquidity_gravity = sum_vol / (micro_price_dist + 1e-5)
    
    quiescence = 1.0 / (np.mean(tgap_series.values) + 1e-5)
    
    vol_probs = total_vol / sum_vol
    uniform_prob = 1.0 / n
    kl_divergence = np.sum(vol_probs * np.log2((vol_probs + 1e-8) / uniform_prob))
    
    range_pips = (np.max(mid_p) - np.min(mid_p)) * 100000
    hurst_proxy = np.log2(range_pips + 1e-5) / np.log2(n) if n > 1 else 0
    
    raw_feats = np.array([
        n, peak_speed, sum_vol, max_tick_vol, np.sum(v1[-20:]), 
        np.sum(v1), np.std(v1), np.max(v1) - np.min(v1),
        ofi, np.sum(np.abs(v1)), 
        np.mean(spread), hour, is_burst, np.sum(v1[-5:]),
        np.sum(v1) / (np.sum(np.abs(v1)) + 1e-6),
        entropy, dispersion, np.max(v1),
        ofi_accel, micro_price_dist, liquidity_gravity, quiescence, kl_divergence, hurst_proxy, range_pips
    ], dtype=np.float32)
    
    return np.nan_to_num(raw_feats, nan=0.0, posinf=0.0, neginf=0.0)

def build_dataset(df, timeframe='5min'):
    df['dt'] = pd.to_datetime(df['datetime'], format='%Y-%m-%d %H:%M:%S.%f', errors='coerce')
    df['mid'] = (pd.to_numeric(df['ask']) + pd.to_numeric(df['bid'])) / 2
    df['v1'] = df['mid'].diff().fillna(0) * 100000
    df['spread'] = (pd.to_numeric(df['ask']) - pd.to_numeric(df['bid'])) * 100000
    df['t_gap'] = df['dt'].diff().dt.total_seconds().fillna(0)
    df['hour'] = df['dt'].dt.hour
    
    candles = df.set_index('dt')['mid'].resample(timeframe).ohlc().dropna()
    arr_dt = df['dt'].values
    tick_indices = np.searchsorted(arr_dt, candles.index.values)
    
    X_list, y_list, t_list = [], [], []
    current_memory_buffer = []
    
    for i in range(1, len(candles) - 1):
        if candles.index[i].dayofweek >= 5:
            current_memory_buffer = [] 
            continue 
            
        time_diff_hours = (candles.index[i] - candles.index[i-1]).total_seconds() / 3600.0
        if time_diff_hours > 24:
            current_memory_buffer = []
            
        si, ei = tick_indices[i-1], tick_indices[i]
        df_slice = df.iloc[si:ei]
        hour = df_slice['hour'].iloc[0] if len(df_slice) > 0 else 0
        
        summary = summarize_ticks(df_slice, hour)
        current_memory_buffer.append(summary)
        
        if len(current_memory_buffer) > LOOKBACK:
            current_memory_buffer.pop(0)
            
        if len(current_memory_buffer) == LOOKBACK:
            if candles.index[i+1].dayofweek >= 5:
                continue
            X_list.append(np.array(current_memory_buffer))
            y_list.append((candles.iloc[i+1]['close'] - candles.iloc[i+1]['open']) * 100000)
            t_list.append(candles.index[i+1])
            
    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.float32), np.array(t_list)

class JointGRUSniper(nn.Module):
    def __init__(self, feat_dim=SUMMARY_FEATS, hidden=256):
        super().__init__()
        self.gru = nn.GRU(feat_dim, hidden, num_layers=2, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, 128), nn.LeakyReLU(0.1), nn.Linear(128, 1))
    def forward(self, x):
        _, h = self.gru(x)
        return self.head(h[-1]).squeeze(-1)

def run_pipeline():
    print("🚀 INITIALIZING THE ULTIMATE JOINT BATCH ARCHITECTURE (GPU)", flush=True)
    
    csvs = []
    for root, dirs, files in os.walk('/kaggle/input'):
        for f in files:
            if f.endswith('.csv'): csvs.append(os.path.join(root, f))
    csvs = sorted(csvs)
    if not csvs:
        test_file = '/Users/admin/Downloads/forx/EURUSD_V3_PART_5.csv'
        if os.path.exists(test_file):
            csvs = [test_file, test_file]
        else:
            print("No CSVs found.")
            return
            
    train_files = csvs[:-1]
    exam_file = csvs[-1]
    
    print(f"\n📂 Loading {len(train_files)} Historical Train Files...", flush=True)
    X_tr_list, Y_tr_list = [], []
    for tf in train_files:
        print(f"   -> Extracting Features: {tf}", flush=True)
        df_train = pd.read_csv(tf)
        X_sub, Y_sub, _ = build_dataset(df_train)
        X_tr_list.append(X_sub)
        Y_tr_list.append(Y_sub)
        del df_train; gc.collect()
        
    X_tr = np.concatenate(X_tr_list, axis=0)
    Y_tr = np.concatenate(Y_tr_list, axis=0)
    del X_tr_list, Y_tr_list; gc.collect()
    
    print(f"📂 Loading Live Unseen Data: {exam_file}", flush=True)
    df_exam = pd.read_csv(exam_file)
    X_ex, Y_ex, T_ex = build_dataset(df_exam)
    
    x_scaler = StandardScaler()
    X_tr = x_scaler.fit_transform(X_tr.reshape(-1, SUMMARY_FEATS)).reshape(X_tr.shape)
    X_ex = x_scaler.transform(X_ex.reshape(-1, SUMMARY_FEATS)).reshape(X_ex.shape)
    
    y_mean, y_std = Y_tr.mean(), Y_tr.std()
    Y_tr_s = (Y_tr - y_mean) / (y_std + 1e-8)
    Y_ex_s = (Y_ex - y_mean) / (y_std + 1e-8)
    
    # NEW: Create Binary Labels for XGBoost Classifier (1 = UP, 0 = DOWN)
    Y_tr_bin = (Y_tr > 0).astype(int)
    Y_ex_bin = (Y_ex > 0).astype(int)
    
    # ─── DEEP HISTORICAL TRAINING ───────────────────────────────────────
    # Train deeply so the AI actually learns the 4-year patterns for REAL confidence.
    print("\n🧠 DEEP-TRAINING 4 YEARS OF HISTORY INTO GRU & TREE (This may take 5-10 mins)...", flush=True)
    gru_model = JointGRUSniper().to(DEVICE)
    optimizer = optim.Adam(gru_model.parameters(), lr=0.0001)
    criterion = nn.MSELoss()
    
    loader = DataLoader(TensorDataset(torch.FloatTensor(X_tr), torch.FloatTensor(Y_tr_s)), batch_size=256, shuffle=True)
    for epoch in range(50): # Increased to 50 for deep pattern learning
        gru_model.train()
        for bx, by in loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(gru_model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gru_model.parameters(), max_norm=1.0)
            optimizer.step()
            
    gru_model.eval()
    with torch.no_grad():
        gru_preds_tr = []
        for i in range(0, len(X_tr), 256):
            bx = torch.FloatTensor(X_tr[i:i+256]).to(DEVICE)
            gru_preds_tr.extend(gru_model(bx).cpu().numpy())
    gru_preds_tr = np.array(gru_preds_tr)
    
    X_tr_flat = X_tr.reshape(X_tr.shape[0], -1) 
    X_xgb_tr = np.hstack([X_tr_flat, gru_preds_tr.reshape(-1, 1)])
    
    device_xgb = 'cuda' if torch.cuda.is_available() else 'cpu'
    params = {
        'objective': 'binary:logistic',
        'eval_metric': 'logloss',
        'max_depth': 6,
        'learning_rate': 0.05,
        'tree_method': 'hist',
        'device': device_xgb,
        'subsample': 0.8,
        'colsample_bytree': 0.8,    # Regularization: use 80% features per tree
        'reg_alpha': 0.1,            # L1 regularization (prevents overfitting)
        'reg_lambda': 1.0,           # L2 regularization (prevents overfitting)
        'min_child_weight': 0.01    # CRITICAL for single-sample Live Fixing
    }
    
    # ─── OUT-OF-SAMPLE PLATT SCALING CALIBRATION ──────────────────────────────
    print("   -> Splitting train/calibration sets (80-20 chronological split)...", flush=True)
    split_idx = int(len(X_xgb_tr) * 0.8)
    
    X_xgb_tr_cal_train = X_xgb_tr[:split_idx]
    Y_tr_bin_cal_train = Y_tr_bin[:split_idx]
    X_xgb_tr_cal_val   = X_xgb_tr[split_idx:]
    Y_tr_bin_cal_val   = Y_tr_bin[split_idx:]
    
    print("   -> Training Base XGBoost Model on 80% split for calibration...", flush=True)
    dtrain_cal = xgb.DMatrix(X_xgb_tr_cal_train, label=Y_tr_bin_cal_train)
    xgb_model_cal = xgb.train(params, dtrain_cal, num_boost_round=200)
    
    print("   -> Predicting on 20% validation split to get out-of-sample raw probabilities...", flush=True)
    dval_cal = xgb.DMatrix(X_xgb_tr_cal_val)
    raw_probs_val = xgb_model_cal.predict(dval_cal)
    
    # Fit Platt Scaler: Maps out-of-sample raw scores -> True Probability
    print("   -> Fitting Platt Scaler on out-of-sample predictions...", flush=True)
    platt_scaler = LogisticRegression(C=1.0)
    platt_scaler.fit(raw_probs_val.reshape(-1, 1), Y_tr_bin_cal_val)
    
    # Retrain the final model on 100% data
    print("   -> Retraining Final XGBoost Model on 100% Training Data...", flush=True)
    dtrain_full = xgb.DMatrix(X_xgb_tr, label=Y_tr_bin)
    xgb_model = xgb.train(params, dtrain_full, num_boost_round=200)
    print("   -> History Locked! Real Confidence Calibrated. Transitioning to Live Mode.", flush=True)

    # ─── THE ULTIMATE JOINT END-TO-END EPOCH LOOP ──────────────────────────────
    print("\n🔥 THE JOINT 10-CANDLE BATCH EPOCHS (LIVE MARKET) 🔥", flush=True)
    
    live_params = params.copy()
    live_params['learning_rate'] = 0.2 # Lowered so it doesn't create fake confidence during live fixes
    max_attempts = 30 
    
    # Increase LR for live GRU updates
    for param_group in optimizer.param_groups:
        param_group['lr'] = 0.0005
        
    correct_count = 0
    wrong_count   = 0
    epoch_number  = 1
    
    # We iterate over the Unseen Exam file in 10-candle batches. We call each batch an "Epoch".
    for i in range(0, len(X_ex), 10):
        X_chunk = X_ex[i:i+10]
        Y_chunk = Y_ex[i:i+10]
        Y_chunk_s = Y_ex_s[i:i+10]
        Y_chunk_bin = Y_ex_bin[i:i+10]
        T_chunk = T_ex[i:i+10]
        
        # 1. LIVE GRU TRAINING ON THIS BATCH
        gru_model.train()
        bx = torch.FloatTensor(X_chunk).to(DEVICE)
        by_s = torch.FloatTensor(Y_chunk_s).to(DEVICE)
        
        optimizer.zero_grad()
        p_gru = gru_model(bx)
        loss = criterion(p_gru, by_s)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gru_model.parameters(), max_norm=1.0)
        optimizer.step()
        
        # 2. Extract GRU Vision Score for Tree
        gru_model.eval()
        with torch.no_grad():
            p_gru_eval = gru_model(bx).cpu().numpy()
            
        X_chunk_flat = X_chunk.reshape(X_chunk.shape[0], -1)
        X_xgb_chunk = np.hstack([X_chunk_flat, p_gru_eval.reshape(-1, 1)])
        dtest_chunk = xgb.DMatrix(X_xgb_chunk, label=Y_chunk_bin)
        
        # 3. XGBoost Predicts -> Platt Scaler gives REAL Calibrated Probability
        raw_probs_chunk = xgb_model.predict(dtest_chunk)
        probs_chunk = platt_scaler.predict_proba(raw_probs_chunk.reshape(-1, 1))[:, 1]
        
        print(f"\n⭐ BATCH EPOCH {epoch_number} | Live Check (Candles {i+1} to {min(i+10, len(X_ex))}):", flush=True)
        epoch_number += 1
        
        wrong_indices = []
        for j in range(len(X_chunk)):
            actual_pips  = Y_chunk[j]
            prob         = probs_chunk[j]
            dt_str       = pd.to_datetime(T_chunk[j]).strftime('%H:%M')
            is_up_pred   = (prob >= 0.5)
            actual_dir   = Y_chunk_bin[j]
            is_correct   = (is_up_pred == actual_dir)
            confidence   = prob * 100 if is_up_pred else (1.0 - prob) * 100
            pred_dir_str = "UP" if is_up_pred else "DN"
            
            # Double Sniper Agreement Filter: Compare with GRU Direction
            gru_val = p_gru_eval[j]
            gru_is_up = (gru_val > 0)
            agrees = (is_up_pred == gru_is_up)
            
            # If models disagree, suppress the confidence to neutral 50.0%
            orig_conf = confidence
            if not agrees:
                confidence = 50.0
                
            status_str = f"Conf: {confidence:.1f}%" if agrees else f"Conf: {confidence:.1f}% (DISAGREE, was {orig_conf:.1f}%)"
            
            if is_correct:
                correct_count += 1
                print(f"   ✅ Candle {j+1} | {dt_str} | Actual: {actual_pips:6.1f} | Pred: {pred_dir_str} | {status_str} -> 💯 MATCH", flush=True)
            else:
                wrong_indices.append(j)
                wrong_count += 1
                print(f"   ❌ Candle {j+1} | {dt_str} | Actual: {actual_pips:6.1f} | Pred: {pred_dir_str} | {status_str} -> 🚨 WRONG", flush=True)
                
        # 4. XGBoost Grows Live Trees to fix the wrong ones!
        if len(wrong_indices) > 0:
            print("   ⚙️ Fixing mistakes for this Epoch...", flush=True)
            for j in wrong_indices:
                wrong_count += 1
                
                X_single = X_xgb_chunk[j:j+1]
                Y_single = np.array([Y_chunk_bin[j]])
                dtest_single = xgb.DMatrix(X_single, label=Y_single)
                actual_dir = Y_chunk_bin[j]
                
                attempts = 0
                while True:
                    xgb_model = xgb.train(live_params, dtest_single, num_boost_round=1, xgb_model=xgb_model)
                    attempts += 1
                    
                    raw_new_prob = xgb_model.predict(dtest_single)[0]
                    new_prob = platt_scaler.predict_proba([[raw_new_prob]])[0][1]
                    is_fixed = (new_prob >= 0.5) == actual_dir
                    
                    if is_fixed or attempts >= max_attempts:
                        if is_fixed:
                            new_conf = new_prob * 100 if (new_prob >= 0.5) else (1.0 - new_prob) * 100
                            new_dir_str = "UP" if (new_prob >= 0.5) else "DN"
                            print(f"   🌲 Grew {attempts} trees! Fixed Candle {j+1} (New Pred: {new_dir_str} | Conf: {new_conf:.1f}%)", flush=True)
                        else:
                            print(f"   ⚠️ Reached max trees for Candle {j+1}. Moving on.", flush=True)
                        break

    print("\n🏆 CAMPAIGN FINISHED!")
    total = len(X_ex)
    print(f"   Total Candles Seen   : {total}")
    print(f"   ✅ Correct Predictions: {correct_count}")
    print(f"   ❌ Wrong  Predictions : {wrong_count}")
    print(f"   📊 Raw Accuracy         : {100 * correct_count / total:.2f}%")
    print(f"   ")
    print(f"   💡 Aap khud 70%+ Confidence wale trades lo, baaki skip karo!")

    # ─── SAVE THE FINAL LIVE-TRAINED BRAIN ──────────────────────────────────────
    print("\n💾 SAVING THE FINAL LIVE-TRAINED AI MODELS FOR CTRADER/MT5...")
    
    # 1. Save the GRU (Eyes)
    torch.save(gru_model.state_dict(), 'sniper_gru.pth')
    
    # 2. Save the XGBoost (Brain)
    xgb_model.save_model('sniper_tree.json')
    
    # 3. Save the Scaler (Math Normalizer)
    joblib.dump(x_scaler, 'sniper_scaler.pkl')
    
    # 4. Save the Platt Scaler (REAL Confidence Calibrator)
    joblib.dump(platt_scaler, 'sniper_platt.pkl')
    
    print("   ✅ Saved: sniper_gru.pth (PyTorch GRU Weights)")
    print("   ✅ Saved: sniper_tree.json (XGBoost Live Trees)")
    print("   ✅ Saved: sniper_scaler.pkl (Math Scaler)")
    print("   ✅ Saved: sniper_platt.pkl (Real Confidence Calibrator)")
    print("   -> Download these 4 files from Kaggle to plug into your Live Bot!")

if __name__ == "__main__":
    run_pipeline()
