import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
import os, gc, time

# ── CONFIG ────────────────────────────────────────────────────────
LOOKBACK      = 10    
BATCH_SIZE    = 1     
BASE_EPOCHS   = 30    # Initial Batch Training on History
ONLINE_LR     = 0.0001 # Safer learning rate for emergency live updates
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SUMMARY_FEATS = 25    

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
    
    # 1. OFI & OFI Acceleration (Order Flow Speed)
    half = n // 2
    ofi_1 = np.sum(ask_v[:half]) - np.sum(bid_v[:half])
    ofi_2 = np.sum(ask_v[half:]) - np.sum(bid_v[half:])
    ofi = ofi_1 + ofi_2
    ofi_accel = ofi_2 - ofi_1
    
    # 2. Shannon Entropy (Chaos)
    sum_vol = np.sum(total_vol) + 1e-6
    p_bid = (np.sum(bid_v) + 1e-5) / sum_vol
    p_ask = 1.0 - p_bid
    entropy = - (p_bid * np.log2(p_bid + 1e-5) + p_ask * np.log2(p_ask + 1e-5))
    
    # 3. Brownian Motion Dispersion
    dispersion = np.var(v1) / np.sqrt(n) if n > 0 else 0
    
    # 4. Micro-Price Convergence (Hidden Liquidity Pull)
    vwap = np.sum(mid_p * total_vol) / sum_vol
    micro_price_dist = np.abs(mid_p[-1] - vwap) * 100000 
    
    # 5. Liquidity Gravity (Volume Weight Attraction)
    liquidity_gravity = sum_vol / (micro_price_dist + 1e-5)
    
    # 6. Pre-Pulse Quiescence (Silence before the Trap)
    quiescence = 1.0 / (np.mean(tgap_series.values) + 1e-5)
    
    # 7. KL-Divergence (HFT Algo Anomaly Detector)
    vol_probs = total_vol / sum_vol
    uniform_prob = 1.0 / n
    kl_divergence = np.sum(vol_probs * np.log2((vol_probs + 1e-8) / uniform_prob))
    
    # 8. Hurst Persistence Proxy (Trending vs Ranging Trap)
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
    
    # 🚨 CRITICAL FIX: Replace any NaN or Infinity values with 0 so the Neural Network doesn't crash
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

class OnlineGRUSniper(nn.Module):
    def __init__(self, feat_dim=SUMMARY_FEATS, hidden=256):
        super().__init__()
        self.gru = nn.GRU(feat_dim, hidden, num_layers=2, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, 128), nn.LeakyReLU(0.1), nn.Linear(128, 1))
    def forward(self, x):
        _, h = self.gru(x)
        return self.head(h[-1]).squeeze(-1)

def run_pipeline():
    print("🚀 INITIALIZING ONLINE REINFORCEMENT LEARNING ARCHITECTURE", flush=True)
    
    csvs = []
    for root, dirs, files in os.walk('/kaggle/input'):
        for f in files:
            if f.endswith('.csv'): csvs.append(os.path.join(root, f))
    csvs = sorted(csvs)
    if not csvs:
        print("No CSVs found. Add dataset to Kaggle.")
        return
            
    train_files = csvs[:-1]
    exam_file = csvs[-1]
    
    print(f"\n📂 Loading {len(train_files)} Historical Train Files...", flush=True)
    X_tr_list, Y_tr_list = [], []
    for tf in train_files:
        print(f"   -> Processing: {tf}", flush=True)
        df_train = pd.read_csv(tf)
        X_sub, Y_sub, _ = build_dataset(df_train)
        X_tr_list.append(X_sub)
        Y_tr_list.append(Y_sub)
        del df_train; gc.collect()
        
    X_tr = np.concatenate(X_tr_list, axis=0)
    Y_tr = np.concatenate(Y_tr_list, axis=0)
    del X_tr_list, Y_tr_list; gc.collect()
    
    print(f"📂 Loading Live Unseen Data: {exam_file}")
    df_exam = pd.read_csv(exam_file)
    X_ex, Y_ex, T_ex = build_dataset(df_exam)
    
    x_scaler = StandardScaler()
    X_tr = x_scaler.fit_transform(X_tr.reshape(-1, SUMMARY_FEATS)).reshape(X_tr.shape)
    X_ex = x_scaler.transform(X_ex.reshape(-1, SUMMARY_FEATS)).reshape(X_ex.shape)
    
    y_mean, y_std = Y_tr.mean(), Y_tr.std()
    Y_tr_s = (Y_tr - y_mean) / (y_std + 1e-8)
    Y_ex_s = (Y_ex - y_mean) / (y_std + 1e-8)
    
    model = OnlineGRUSniper().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=0.0001)
    criterion = nn.MSELoss()
    
    print("\n🧠 PHASE 1: Base Batch Training (Reading History)...", flush=True)
    loader = DataLoader(TensorDataset(torch.FloatTensor(X_tr), torch.FloatTensor(Y_tr_s)), batch_size=64, shuffle=True)
    for epoch in range(BASE_EPOCHS):
        model.train()
        for bx, by in loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0) # Prevent explosion
            optimizer.step()
        print(f"   Historical Epoch {epoch+1}/{BASE_EPOCHS} completed.", flush=True)

    print("\n🔥 PHASE 2: LIVE ONLINE LEARNING ON UNSEEN DATA (The Lock & Fix Loop) 🔥", flush=True)
    # We increase the learning rate so it fixes mistakes aggressively in live market
    for param_group in optimizer.param_groups:
        param_group['lr'] = ONLINE_LR

    correct_count = 0
    wrong_count = 0
    emergency_train_count = 0
    
    for i in range(len(X_ex)):
        # 1. Observe & Predict
        model.eval()
        bx = torch.FloatTensor(X_ex[i:i+1]).to(DEVICE)
        by_s = torch.FloatTensor([Y_ex_s[i]]).to(DEVICE)
        actual_pips = Y_ex[i]
        
        with torch.no_grad():
            raw_p = model(bx).cpu().item()
            pred_pips = raw_p * y_std + y_mean
            
        dt_str = pd.to_datetime(T_ex[i]).strftime('%Y-%m-%d %H:%M')
        
        # 2. Check if Correct
        is_correct = (pred_pips > 0) == (actual_pips > 0)
        
        if is_correct:
            correct_count += 1
            res = "✅ LOCKED"
            if i % 100 == 0: # Print occasionally so we don't flood terminal
                print(f"   {res} [{dt_str}] Actual: {actual_pips:6.1f} | Pred: {pred_pips:6.1f} (No Training Needed)", flush=True)
        else:
            wrong_count += 1
            emergency_train_count += 1
            res = "❌ WRONG!"
            # We print EVERY mistake so the user can see it learning
            print(f"   {res} [{dt_str}] Actual: {actual_pips:6.1f} | Pred: {pred_pips:6.1f} -> 🚨 EMERGENCY TRAINING TRIGGERED!", flush=True)
            
            # 3. The User's Logic: Train UNTIL direction is correct!
            attempts = 0
            max_attempts = 50 # Safety limit to prevent brain explosion
            
            while True:
                model.train()
                optimizer.zero_grad()
                pred_train = model(bx)
                loss = criterion(pred_train, by_s)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0) # Prevent explosion
                optimizer.step()
                
                attempts += 1
                
                # Check if the direction is fixed now
                model.eval()
                with torch.no_grad():
                    new_p = model(bx).cpu().item()
                    new_pred_pips = new_p * y_std + y_mean
                    is_fixed = (new_pred_pips > 0) == (actual_pips > 0)
                    
                if is_fixed or attempts >= max_attempts:
                    if is_fixed:
                        print(f"      -> 🔧 Fixed after {attempts} retrains! New Direction is Correct (Pred: {new_pred_pips:6.1f})", flush=True)
                    else:
                        print(f"      -> ⚠️ Hit max 50 retrains. Market too noisy. Moving on...", flush=True)
                    break
            
    print("\n🏆 ONLINE LEARNING CAMPAIGN FINISHED!")
    print(f"   Total Unseen Candles Traded: {len(X_ex)}")
    print(f"   Total Correct (Locked): {correct_count}")
    print(f"   Total Emergency Retrains: {emergency_train_count}")
    print(f"   Final Live Accuracy: {100 * correct_count / len(X_ex):.2f}%")
    print("\n✅ THE AI NEVER FROZE ITS BRAIN. IT LEARNED UNTIL THE VERY LAST CANDLE.")

if __name__ == "__main__":
    run_pipeline()
