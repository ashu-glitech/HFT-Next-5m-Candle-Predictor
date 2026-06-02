import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import os, gc, time

# ── CONFIG ────────────────────────────────────────────────────────
LOOKBACK      = 10    
BATCH_SIZE    = 1     
EPOCHS        = 30   
LR            = 0.0001 
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SUMMARY_FEATS = 18    # Increased to hold Math & Physics features

def summarize_ticks(df_slice, hour):
    n = len(df_slice)
    if n < 5: return np.zeros(SUMMARY_FEATS, dtype=np.float32)
    
    ask_v = df_slice['ask_vol'].values
    bid_v = df_slice['bid_vol'].values
    v1 = df_slice['v1'].values
    spread = df_slice['spread'].values
    total_vol = ask_v + bid_v
    
    tgap_series = df_slice['t_gap']
    rolling_time = tgap_series.rolling(min(n,20)).sum().dropna().values
    peak_speed = np.min(rolling_time) if len(rolling_time) > 0 else 999
    
    max_tick_vol = np.max(total_vol)
    is_burst = 1 if (peak_speed < 3 or max_tick_vol > (np.mean(total_vol)*10)) else 0
    
    # Maths & Chemistry Features
    # 1. Order Flow Imbalance (OFI)
    ofi = np.sum(ask_v) - np.sum(bid_v)
    
    # 2. Shannon Entropy (Order Book Chaos)
    p_bid = (np.sum(bid_v) + 1e-5) / (np.sum(total_vol) + 2e-5)
    p_ask = 1.0 - p_bid
    entropy = - (p_bid * np.log2(p_bid + 1e-5) + p_ask * np.log2(p_ask + 1e-5))
    
    # 3. Brownian Motion Dispersion (Physics)
    variance_returns = np.var(v1)
    dispersion = variance_returns / np.sqrt(n) if n > 0 else 0
    
    return np.array([
        n, peak_speed, np.sum(total_vol), max_tick_vol, np.sum(v1[-20:]), 
        np.sum(v1), np.std(v1), np.max(v1) - np.min(v1),
        ofi, np.sum(np.abs(v1)), 
        np.mean(spread), hour, is_burst, np.sum(v1[-5:]),
        np.sum(v1) / (np.sum(np.abs(v1)) + 1e-6),
        entropy, dispersion, np.max(v1)
    ], dtype=np.float32)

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
    
    print("⏳ Building Memory Window (Applying Weekend Flush Logic)...", flush=True)
    for i in range(1, len(candles) - 1):
        # Check if the candle itself is on a weekend (Saturday=5, Sunday=6)
        if candles.index[i].dayofweek >= 5:
            current_memory_buffer = [] # keep memory flushed
            continue # Skip weekend candles entirely!
            
        # Calculate time gap between current candle and previous candle
        time_diff_hours = (candles.index[i] - candles.index[i-1]).total_seconds() / 3600.0
        
        # WEEKEND MEMORY FLUSH LOGIC
        if time_diff_hours > 24:
            # Weekend detected! Delete GRU memory buffer to prevent dead momentum carryover.
            current_memory_buffer = []
            
        si, ei = tick_indices[i-1], tick_indices[i]
        df_slice = df.iloc[si:ei]
        hour = df_slice['hour'].iloc[0] if len(df_slice) > 0 else 0
        
        summary = summarize_ticks(df_slice, hour)
        current_memory_buffer.append(summary)
        
        # Keep only the last LOOKBACK (10) summaries in memory
        if len(current_memory_buffer) > LOOKBACK:
            current_memory_buffer.pop(0)
            
        # Only predict if we have a FULL 10-candle memory (Bypass first 10 candles after weekend)
        if len(current_memory_buffer) == LOOKBACK:
            # Ensure the target candle is also not on a weekend
            if candles.index[i+1].dayofweek >= 5:
                continue
            
            X_list.append(np.array(current_memory_buffer))
            # Target is the next candle's body size
            y_list.append((candles.iloc[i+1]['close'] - candles.iloc[i+1]['open']) * 100000)
            t_list.append(candles.index[i+1])
            
    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.float32), np.array(t_list)

class HybridGRUSniper(nn.Module):
    def __init__(self, feat_dim=SUMMARY_FEATS, hidden=256):
        super().__init__()
        self.gru = nn.GRU(feat_dim, hidden, num_layers=2, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, 128), nn.LeakyReLU(0.1), nn.Linear(128, 1))
    def forward(self, x):
        _, h = self.gru(x)
        return self.head(h[-1]).squeeze(-1)

def train_gru(X_tr, Y_tr_s, X_ex, Y_ex_s, Y_ex, y_mean, y_std):
    print("\n🧠 PHASE 1: Training GRU (The Sequence Reader Eyes)...", flush=True)
    loader = DataLoader(TensorDataset(torch.FloatTensor(X_tr), torch.FloatTensor(Y_tr_s)), batch_size=1, shuffle=False)
    e_loader = DataLoader(TensorDataset(torch.FloatTensor(X_ex), torch.FloatTensor(Y_ex_s), torch.FloatTensor(Y_ex)), batch_size=1)
    
    model = HybridGRUSniper().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()
    
    for epoch in range(EPOCHS):
        model.train()
        for bx, by in loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()
            
        model.eval()
        e_c, e_tot = 0, 0
        with torch.no_grad():
            for bx, by_s, by_r in e_loader:
                p = model(bx.to(DEVICE)).cpu()
                p_pips = p * y_std + y_mean
                e_c += ((p_pips > 0) == (by_r > 0)).sum().item()
                e_tot += 1
        print(f"   GRU Epoch {epoch+1}/{EPOCHS} | Unseen Test Acc: {100*e_c/e_tot:.1f}%", flush=True)
        
    return model

def extract_gru_predictions(model, X, y_mean, y_std):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(len(X)):
            bx = torch.FloatTensor(X[i:i+1]).to(DEVICE)
            p = model(bx).cpu().item()
            preds.append(p * y_std + y_mean)
    return np.array(preds)

def train_xgboost(X_tr, Y_tr, X_ex, Y_ex, gru_preds_tr, gru_preds_ex, T_ex):
    print("\n🌳 PHASE 2: Training XGBoost (The Unforgettable Decision Tree Brain)...", flush=True)
    # We will pass the GRU's prediction as an extra feature to the Tree
    # XGBoost features = Last candle's summary features (18) + GRU prediction (1)
    X_xgb_tr = np.hstack([X_tr[:, -1, :], gru_preds_tr.reshape(-1, 1)])
    X_xgb_ex = np.hstack([X_ex[:, -1, :], gru_preds_ex.reshape(-1, 1)])
    
    dtrain = xgb.DMatrix(X_xgb_tr, label=Y_tr)
    dtest = xgb.DMatrix(X_xgb_ex, label=Y_ex)
    
    # We create a custom evaluation metric to print exactly what the user wants:
    # "Tree X: Y wrong candles remaining"
    def custom_eval(preds, dmatrix):
        labels = dmatrix.get_label()
        wrong_count = int(np.sum((preds > 0) != (labels > 0)))
        return 'wrong_candles', wrong_count

    params = {
        'objective': 'reg:squarederror',
        'max_depth': 6,
        'learning_rate': 0.05,
        'tree_method': 'hist',
        'subsample': 0.8
    }
    
    print("\n🌲 [TREE-BY-TREE MEMORY LOG - Gradient Boosting Proof]", flush=True)
    evals_result = {}
    
    class PrintErrorCallback(xgb.callback.TrainingCallback):
        def after_iteration(self, model, epoch, evals_log):
            wrong = int(evals_log['eval']['wrong_candles'][-1])
            locked = len(Y_ex) - wrong
            # Print every 20 trees to not flood the terminal
            if (epoch+1) % 20 == 0 or epoch == 0:
                print(f"   🌳 Tree {epoch+1:3d} (Dimaag {epoch+1}): {wrong:4d} wrong candles remaining ({locked:4d} correct candles LOCKED)", flush=True)
            return False

    xgb_model = xgb.train(
        params,
        dtrain,
        num_boost_round=200,
        evals=[(dtest, 'eval')],
        custom_metric=custom_eval,
        callbacks=[PrintErrorCallback()],
        verbose_eval=False
    )
    
    # ── FINAL REPORT: LIVE CHECK WITH TIMESTAMPS ──
    print("\n📊 FINAL REPORT: Live Check (Actual vs Pred) on Unseen Data:", flush=True)
    final_preds = xgb_model.predict(dtest)
    
    # Print the first 5 predictions for inspection
    for i in range(min(5, len(Y_ex))):
        act = Y_ex[i]
        pre = final_preds[i]
        dt_str = pd.to_datetime(T_ex[i]).strftime('%Y-%m-%d %H:%M')
        res = "✅" if (act>0)==(pre>0) else "❌"
        print(f"      {res} [{dt_str}] Body: {act:6.1f} | Pred: {pre:6.1f} pips", flush=True)
        
    return xgb_model

def run_pipeline():
    print("🚀 INITIALIZING HYBRID GRU-XGBOOST ARCHITECTURE", flush=True)
    
    # Find CSVs
    csvs = []
    for root, dirs, files in os.walk('/kaggle/input'):
        for f in files:
            if f.endswith('.csv'): csvs.append(os.path.join(root, f))
    csvs = sorted(csvs)
    if not csvs:
        # Use local file if not on kaggle for testing
        test_file = '/Users/admin/Downloads/forx/EURUSD_V3_PART_5.csv'
        if os.path.exists(test_file):
            csvs = [test_file, test_file] # Fake train/test for local
        else:
            print("No CSVs found.")
            return
            
    train_files = csvs[:-1]
    exam_file = csvs[-1]
    
    print(f"\n📂 Loading {len(train_files)} Train Files and Building Memory Windows...")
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
    
    print(f"📂 Loading Unseen Exam File: {exam_file}")
    df_exam = pd.read_csv(exam_file)
    X_ex, Y_ex, T_ex = build_dataset(df_exam)
    
    x_scaler = StandardScaler()
    X_tr = x_scaler.fit_transform(X_tr.reshape(-1, SUMMARY_FEATS)).reshape(X_tr.shape)
    X_ex = x_scaler.transform(X_ex.reshape(-1, SUMMARY_FEATS)).reshape(X_ex.shape)
    
    y_mean, y_std = Y_tr.mean(), Y_tr.std()
    Y_tr_s = (Y_tr - y_mean) / (y_std + 1e-8)
    Y_ex_s = (Y_ex - y_mean) / (y_std + 1e-8)
    
    # Phase 1: Train GRU
    gru_model = train_gru(X_tr, Y_tr_s, X_ex, Y_ex_s, Y_ex, y_mean, y_std)
    
    # Phase 2: Extract GRU predictions
    print("\n⚡ Extracting GRU Sequence Predictions...", flush=True)
    gru_preds_tr = extract_gru_predictions(gru_model, X_tr, y_mean, y_std)
    gru_preds_ex = extract_gru_predictions(gru_model, X_ex, y_mean, y_std)
    
    # Phase 3: Train XGBoost (The Final Brain)
    xgb_model = train_xgboost(X_tr, Y_tr, X_ex, Y_ex, gru_preds_tr, gru_preds_ex, T_ex)
    
    print("\n✅ HYBRID PIPELINE COMPLETED SUCESSFULLY!", flush=True)

if __name__ == "__main__":
    run_pipeline()
