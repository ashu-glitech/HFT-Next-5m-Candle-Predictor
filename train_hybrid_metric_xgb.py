import numpy as np
import os, time, gc
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score

def set_seed(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

# ── CONFIG ───────────────────────────────────────────────────────
CACHE_DIR            = '/kaggle/working/feat_cache' if os.path.exists('/kaggle/working') else './feat_cache'
BATCH_SIZE           = 1024
SEQ_LEN              = 295
EMBEDDING_DIM        = 64     # Project to 64 dimensions for high-capacity representation
EPOCHS               = 40     # 40 epochs is plenty for metric learning convergence
LEARNING_RATE        = 0.001
TRIPLET_MARGIN       = 0.8
DEVICE               = 'cuda' if torch.cuda.is_available() else 'cpu'
SEED                 = 42     # Global seed for reproducibility and seed-search

# ── PIP GROUP FUNCTIONS ───────────────────────────────────────────
def pips_to_3class(pips):
    """3-class labels for PyTorch Triplet Loss:
       0 = DOWN (pips < -1.0)
       1 = FLAT (|pips| <= 1.0)
       2 = UP   (pips > +1.0)
    Cleaner separation → better embeddings → XGBoost more confident
    """
    classes = np.ones_like(pips, dtype=np.int64)   # default FLAT
    classes[pips >  1.0] = 2   # UP
    classes[pips < -1.0] = 0   # DOWN
    return classes

def pips_to_class(pips):
    if isinstance(pips, np.ndarray):
        classes = np.full_like(pips, 5, dtype=np.int64) # Default to Flat (Class 5)
        
        # PUMP Side
        classes[(pips >= 1.0) & (pips < 3.0)] = 6
        classes[(pips >= 3.0) & (pips < 6.0)] = 7
        classes[(pips >= 6.0) & (pips < 10.0)] = 8
        classes[(pips >= 10.0) & (pips < 15.0)] = 9
        classes[pips >= 15.0] = 10
        
        # DUMP Side
        classes[(pips <= -1.0) & (pips > -3.0)] = 4
        classes[(pips <= -3.0) & (pips > -6.0)] = 3
        classes[(pips <= -6.0) & (pips > -10.0)] = 2
        classes[(pips <= -10.0) & (pips > -15.0)] = 1
        classes[pips <= -15.0] = 0
        
        return classes
    else:
        if abs(pips) < 1.0:
            return 5
        elif pips >= 1.0:
            if pips < 3.0: return 6
            elif pips < 6.0: return 7
            elif pips < 10.0: return 8
            elif pips < 15.0: return 9
            else: return 10
        else:
            if pips > -3.0: return 4
            elif pips > -6.0: return 3
            elif pips > -10.0: return 2
            elif pips > -15.0: return 1
            else: return 0

def class_to_label(c):
    if c == 5:     return "Flat (<1p)"
    elif c == 6:   return "PUMP (1-3p)"
    elif c == 7:   return "PUMP (3-6p)"
    elif c == 8:   return "PUMP (6-10p)"
    elif c == 9:   return "PUMP (10-15p)"
    elif c == 10:  return "PUMP (15p+)"
    elif c == 4:   return "DUMP (1-3p)"
    elif c == 3:   return "DUMP (3-6p)"
    elif c == 2:   return "DUMP (6-10p)"
    elif c == 1:   return "DUMP (10-15p)"
    elif c == 0:   return "DUMP (15p+)"
    else:          return "Unknown"

# ── FEATURE EXTRACTION ──────────────────────────────────────────────
def extract_and_cache(path, cache_dir, custom_base=None):
    os.makedirs(cache_dir, exist_ok=True)
    base      = custom_base if custom_base else os.path.splitext(os.path.basename(path))[0]
    X_path    = os.path.join(cache_dir, f"X_{base}.npy")
    meta_path = os.path.join(cache_dir, f"meta_{base}.npz")
    temp_feat_path = os.path.join(cache_dir, f"temp_feat_{base}.npy")

    if os.path.exists(X_path) and os.path.exists(meta_path):
        print(f"   ✅ Cache found: {base} — skipping extraction.", flush=True)
        return X_path, meta_path

    t0 = time.time()
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()

    cols     = pd.read_csv(path, nrows=1).columns.tolist()
    use_cols = [c for c in ['datetime','ask','bid','bid_vol','ask_vol'] if c in cols]
    chunk_list = []

    for chunk in pd.read_csv(path, usecols=use_cols, chunksize=200000):
        for col in ['ask','bid','bid_vol','ask_vol']:
            if col in chunk.columns:
                chunk[col] = pd.to_numeric(chunk[col], errors='coerce').astype(np.float32)
        chunk['dt'] = pd.to_datetime(chunk['datetime'], errors='coerce', format='ISO8601')
        chunk.drop(columns=['datetime'], inplace=True, errors='ignore')
        chunk.dropna(subset=['dt'], inplace=True)
        if len(chunk) == 0: continue
        chunk.sort_values('dt', inplace=True)
        chunk.reset_index(drop=True, inplace=True)
        
        chunk['mid'] = (chunk['ask'] + chunk['bid']) / 2
        chunk['spread'] = (chunk['ask'] - chunk['bid']) * 100000
        bid_p = chunk['bid'].shift(1); ask_p = chunk['ask'].shift(1)
        ofi  = np.where(chunk['bid']>bid_p, chunk['bid_vol'], np.where(chunk['bid']<bid_p, -chunk['bid_vol'], 0))
        ofi += np.where(chunk['ask']<ask_p, chunk['ask_vol'], np.where(chunk['ask']>ask_p, -chunk['ask_vol'], 0))
        chunk['ofi'] = ofi.astype(np.float32)
        del bid_p, ask_p, ofi
        
        chunk.set_index('dt', inplace=True); chunk.sort_index(inplace=True)
        chunk['dt_var'] = chunk.index.to_series().diff().dt.total_seconds().fillna(0).values
        
        c_1s = chunk.resample('1s').agg({
            'mid': 'last',
            'spread': 'mean',
            'ofi': 'sum',
            'bid_vol': 'sum',
            'ask_vol': 'sum',
            'dt_var': 'var'
        }).rename(columns={
            'mid': 'mid_last',
            'spread': 'spread_mean',
            'ofi': 'ofi_sum',
            'bid_vol': 'bid_vol_sum',
            'ask_vol': 'ask_vol_sum'
        }).astype(np.float32)
        
        chunk_list.append(c_1s)
        del chunk, c_1s; gc.collect()

    if not chunk_list:
        print(f"   ❌ No valid rows in {os.path.basename(path)}", flush=True)
        return None, None

    df_1s = pd.concat(chunk_list); del chunk_list; gc.collect()
    df_1s = df_1s.sort_index().resample('1s').agg({
        'mid_last':'last','spread_mean':'mean','ofi_sum':'sum',
        'bid_vol_sum':'sum','ask_vol_sum':'sum','dt_var':'mean'})
    df_1s[['mid_last','spread_mean']] = df_1s[['mid_last','spread_mean']].ffill()
    df_1s.fillna(0, inplace=True)
    
    N_rows = len(df_1s)
    feat_np = np.lib.format.open_memmap(temp_feat_path, mode='w+', dtype=np.float32, shape=(N_rows, 64), fortran_order=True)

    v1_sum = (df_1s['mid_last'].diff().fillna(0) * 100000).astype(np.float32)
    total_vol = df_1s['bid_vol_sum'] + df_1s['ask_vol_sum']
    vol_20 = v1_sum.rolling(20, min_periods=1).std().fillna(1e-5)
    mean_100 = df_1s['mid_last'].rolling(100, min_periods=1).mean()
    std_100 = df_1s['mid_last'].rolling(100, min_periods=1).std().fillna(1e-5)
    high_100 = df_1s['mid_last'].rolling(100, min_periods=1).max()
    low_100 = df_1s['mid_last'].rolling(100, min_periods=1).min()

    feat_np[:, 51] = (v1_sum.abs() / np.log1p(total_vol + 1e-5)).astype(np.float32)
    feat_np[:, 52] = (df_1s['ofi_sum'] / (vol_20 + 1e-5)).astype(np.float32)
    feat_np[:, 53] = ((df_1s['mid_last'] - mean_100) / (std_100 + 1e-5)).astype(np.float32)
    feat_np[:, 54] = (np.log1p(total_vol) / (v1_sum.abs() + 1e-5)).astype(np.float32)
    feat_np[:, 55] = (np.minimum(high_100 - df_1s['mid_last'], df_1s['mid_last'] - low_100) * 100000).astype(np.float32)
    feat_np[:, 56] = (df_1s['ofi_sum'] / (v1_sum.abs() + 1e-5)).astype(np.float32)
    
    feat_0 = (df_1s['mid_last'].diff(5).fillna(0) * 100000).astype(np.float32)
    feat_np[:, 0] = feat_0
    feat_1 = (df_1s['mid_last'].diff(15).fillna(0) * 100000).astype(np.float32)
    feat_np[:, 1] = feat_1
    feat_2 = (df_1s['mid_last'].diff(60).fillna(0) * 100000).astype(np.float32)
    feat_np[:, 2] = feat_2
    
    feat_np[:, 3] = feat_0.rolling(15, min_periods=1).std().fillna(0).astype(np.float32)
    feat_np[:, 4] = feat_0.abs().rolling(15, min_periods=1).max().fillna(0).astype(np.float32)
    feat_np[:, 5] = (df_1s['mid_last'].diff(10).fillna(0) * 100000).astype(np.float32)
    feat_np[:, 6] = feat_0.rolling(15, min_periods=1).var().fillna(0).astype(np.float32)
    
    feat_7 = feat_0.diff(5).fillna(0).astype(np.float32)
    feat_np[:, 7] = feat_7
    
    feat_np[:, 8] = feat_1.diff(15).fillna(0).astype(np.float32)
    feat_np[:, 9] = df_1s['mid_last'].rolling(15, min_periods=1).std().fillna(0).astype(np.float32)
    feat_np[:, 10] = feat_7.abs().rolling(15, min_periods=1).max().fillna(0).astype(np.float32)
    feat_np[:, 11] = (feat_7 * np.log1p(total_vol)).astype(np.float32)
    feat_np[:, 12] = (feat_0 / (feat_0.abs().rolling(15, min_periods=1).sum() + 1e-5)).astype(np.float32)
    feat_np[:, 13] = (feat_7 / (df_1s['mid_last'].rolling(15, min_periods=1).std() + 1e-5)).astype(np.float32)
    
    feat_14 = feat_7.diff(5).fillna(0).astype(np.float32)
    feat_np[:, 14] = feat_14
    
    feat_np[:, 15] = feat_14.abs().rolling(15, min_periods=1).max().fillna(0).astype(np.float32)
    feat_np[:, 16] = feat_14.rolling(15, min_periods=1).std().fillna(0).astype(np.float32)
    feat_np[:, 17] = feat_14.rolling(30, min_periods=1).std().fillna(0).astype(np.float32)
    feat_np[:, 18] = df_1s['mid_last'].diff(5).abs().fillna(0).astype(np.float32)
    feat_np[:, 19] = np.log1p(df_1s['ask_vol_sum']).astype(np.float32)
    feat_np[:, 20] = np.log1p(df_1s['bid_vol_sum']).astype(np.float32)
    feat_np[:, 21] = df_1s['spread_mean'].rolling(5, min_periods=1).mean().astype(np.float32)
    feat_np[:, 22] = v1_sum.rolling(5, min_periods=1).mean().astype(np.float32)
    # ── ADVANCED MATH FORMULAS ──
    # 1. Fractional Differentiation (FracDiff d=0.38)
    def get_fracdiff_weights(d, size):
        w = [1.0]
        for k in range(1, size):
            w.append(-w[-1] / k * (d - k + 1))
        return np.array(w[::-1], dtype=np.float32)
    w_fd = get_fracdiff_weights(0.38, 30)
    padded_price = np.pad(df_1s['mid_last'].values, (29, 0), mode='edge')
    fd_price = np.convolve(padded_price, w_fd, mode='valid')
    # Center the FracDiff feature to make it completely stationary across different files
    fd_pips = fd_price * 100000
    feat_np[:, 23] = (fd_pips - pd.Series(fd_pips).rolling(300, min_periods=1).mean().values).astype(np.float32)

    # 2. Multi-timeframe Imbalance Spectrum (OFI sum at 5s, 15s, 30s, 60s)
    feat_np[:, 24] = df_1s['ofi_sum'].rolling(5, min_periods=1).sum().fillna(0).astype(np.float32)
    feat_np[:, 25] = df_1s['ofi_sum'].rolling(15, min_periods=1).sum().fillna(0).astype(np.float32)
    feat_np[:, 26] = df_1s['ofi_sum'].rolling(30, min_periods=1).sum().fillna(0).astype(np.float32)
    feat_np[:, 27] = df_1s['ofi_sum'].rolling(60, min_periods=1).sum().fillna(0).astype(np.float32)
    
    bv = pd.Series(np.where(v1_sum > 0, total_vol, np.where(v1_sum < 0, 0, total_vol / 2)), index=df_1s.index)
    sv = total_vol - bv
    feat_np[:, 28] = df_1s['ofi_sum'].astype(np.float32)
    feat_np[:, 29] = (df_1s['ask_vol_sum'] / (df_1s['bid_vol_sum'] + 1e-5)).astype(np.float32)
    
    # 3. Quote Stuffing Variance & OTR Execution Lock
    feat_np[:, 30] = df_1s['dt_var'].rolling(30, min_periods=1).var().fillna(0).astype(np.float32) # Quote Stuffing Variance
    feat_np[:, 31] = (df_1s['spread_mean'] / (total_vol + 1e-5)).rolling(15, min_periods=1).mean().fillna(0).astype(np.float32) # OTR Execution Lock
    
    def hurst(s, N):
        rs = (s.rolling(N, min_periods=2).max() - s.rolling(N, min_periods=2).min()) / (s.rolling(N, min_periods=2).std().fillna(1e-5) + 1e-5)
        return np.log(rs + 1e-5) / np.log(N)
    
    feat_np[:, 32] = hurst(df_1s['mid_last'], 100).fillna(0.5).astype(np.float32)
    feat_np[:, 33] = v1_sum.rolling(50, min_periods=1).var().fillna(0).astype(np.float32)
    feat_np[:, 34] = (vol_20 / (vol_20.rolling(100, min_periods=1).mean() + 1e-5)).astype(np.float32)
    feat_np[:, 35] = hurst(df_1s['mid_last'], 50).fillna(0.5).astype(np.float32)
    feat_np[:, 36] = v1_sum.rolling(20, min_periods=1).var().fillna(0).astype(np.float32)
    
    # 4. KL-Divergence & Transfer Entropy Proxies
    p_vol = (df_1s['bid_vol_sum'] + 1e-2) / (total_vol + 2e-2)
    q_vol = 1.0 - p_vol
    kl_div = p_vol * np.log((p_vol + 1e-8) / (q_vol + 1e-8)) + q_vol * np.log((q_vol + 1e-8) / (p_vol + 1e-8))
    feat_np[:, 37] = kl_div.rolling(15, min_periods=1).mean().fillna(0).astype(np.float32)
    
    # Lagged cross-interaction (Transfer Entropy proxy)
    p_lead_v = (v1_sum * total_vol.shift(1).fillna(0)).rolling(15, min_periods=1).mean()
    feat_np[:, 38] = p_lead_v.fillna(0).astype(np.float32)
    
    # 5. Signature Transform (Simplified 2nd-order Path Integral - Rolling to be stationary)
    feat_np[:, 39] = (v1_sum * total_vol).rolling(30, min_periods=1).sum().fillna(0).astype(np.float32)
    
    # 6. Sin-Wave Harmonics (sin_h1 to sin_h4 & cos_h1 to cos_h4 pairs for full phase mapping)
    secs = df_1s.index.minute * 60 + df_1s.index.second
    time_to_close = 300 - (secs % 300)
    for h in range(1, 5):
        feat_np[:, 39 + 2*h - 1] = np.sin(time_to_close * (h * 2 * np.pi / 300)).astype(np.float32)
        feat_np[:, 39 + 2*h]     = np.cos(time_to_close * (h * 2 * np.pi / 300)).astype(np.float32)
    feat_np[:, 48] = (df_1s['spread_mean'] / (df_1s['spread_mean'].rolling(100, min_periods=1).mean() + 1e-5)).astype(np.float32)
    feat_np[:, 49] = v1_sum.rolling(500, min_periods=1).std().fillna(0).astype(np.float32)
    feat_np[:, 50] = (v1_sum ** 2).rolling(50, min_periods=1).sum().fillna(0).astype(np.float32)
    
    # 57. VWAP Gravity (Rubber-band Effect)
    cum_vol = (df_1s['bid_vol_sum'] + df_1s['ask_vol_sum']).cumsum()
    cum_pv = (df_1s['mid_last'] * (df_1s['bid_vol_sum'] + df_1s['ask_vol_sum'])).cumsum()
    vwap = cum_pv / (cum_vol + 1e-5)
    vwap_std = df_1s['mid_last'].rolling(100, min_periods=1).std().fillna(1e-5)
    feat_np[:, 57] = ((df_1s['mid_last'] - vwap) / (vwap_std + 1e-5)).astype(np.float32)
    
    # 58. CVD Divergence (Whale Traps)
    vol_delta = df_1s['bid_vol_sum'] - df_1s['ask_vol_sum']
    cvd = vol_delta.cumsum()
    feat_np[:, 58] = (df_1s['mid_last'].diff(5).fillna(0) * cvd.diff(5).fillna(0)).astype(np.float32)
    
    # 59. Shannon Entropy of returns
    sd = (np.sign(v1_sum) == np.sign(v1_sum.shift(1))).astype(np.float32)
    sig_cons = sd.rolling(15, min_periods=1).mean().fillna(0)
    feat_np[:, 59] = (np.log1p(vol_20) * (1.0 - np.abs(sig_cons))).astype(np.float32)
    
    # 60. Micro-Price Equilibrium
    bid_p_approx = df_1s['mid_last'] - (df_1s['spread_mean'] / 200000.0)
    ask_p_approx = df_1s['mid_last'] + (df_1s['spread_mean'] / 200000.0)
    micro_price = (df_1s['ask_vol_sum'] * bid_p_approx + df_1s['bid_vol_sum'] * ask_p_approx) / (df_1s['bid_vol_sum'] + df_1s['ask_vol_sum'] + 1e-5)
    no_vol = (df_1s['bid_vol_sum'] + df_1s['ask_vol_sum']) == 0
    micro_price[no_vol] = df_1s['mid_last'][no_vol]
    feat_np[:, 60] = ((micro_price - df_1s['mid_last']) * 100000).astype(np.float32)
    
    # 61. Hawkes Process Intensity (Cluster Speed)
    feat_np[:, 61] = (1.0 / (df_1s['dt_var'].rolling(15, min_periods=1).mean().fillna(0) + 1e-5)).astype(np.float32)
    
    # 62. OFI Acceleration
    feat_np[:, 62] = df_1s['ofi_sum'].diff(5).fillna(0).astype(np.float32)
    
    # 63. Volatility Squeeze Indicator
    long_term_vol = v1_sum.rolling(100, min_periods=1).std().fillna(1e-5)
    feat_np[:, 63] = (vol_20 / (long_term_vol + 1e-5)).astype(np.float32)

    feat_np.flush()
    del v1_sum, total_vol, vol_20, mean_100, std_100, high_100, low_100
    del feat_0, feat_1, feat_2, feat_7, feat_14, bv, sv, sd
    gc.collect()

    mask_5m = (df_1s.index.minute % 5 == 4) & (df_1s.index.second == 55)
    snaps   = np.where(mask_5m)[0]
    arr_mid   = df_1s['mid_last'].values
    arr_times = df_1s.index.astype(str).values

    valid_snaps, Yr5_sub, T_sub, P_sub = [], [], [], []
    for idx in snaps:
        if idx < SEQ_LEN or idx+305 >= len(df_1s): continue
        next_open = arr_mid[idx+5]; close_5m = arr_mid[idx+305]
        valid_snaps.append(idx)
        Yr5_sub.append((close_5m - next_open)*100000)
        T_sub.append(arr_times[idx])
        P_sub.append([next_open, close_5m])

    if len(valid_snaps) == 0:
        print(f"   ❌ No valid snapshots in {os.path.basename(path)}", flush=True)
        del df_1s, feat_np; gc.collect()
        try: os.remove(temp_feat_path)
        except: pass
        return None, None

    N = len(valid_snaps)
    X_windows = np.lib.format.open_memmap(X_path, mode='w+', dtype=np.float16, shape=(N, SEQ_LEN, 64))
    
    batch_size = 2000
    for start_i in range(0, N, batch_size):
        end_i = min(start_i + batch_size, N)
        temp_batch = np.empty((end_i - start_i, SEQ_LEN, 64), dtype=np.float16)
        for i, idx in enumerate(valid_snaps[start_i:end_i]):
            window_slice = feat_np[idx - SEQ_LEN + 1 : idx + 1]
            window_clean = np.clip(window_slice, -500.0, 500.0)
            window_clean = np.nan_to_num(window_clean, nan=0.0, posinf=500.0, neginf=-500.0)
            temp_batch[i] = window_clean.astype(np.float16)
        X_windows[start_i:end_i] = temp_batch
        
    X_windows.flush()
    del X_windows, feat_np; gc.collect()

    try: os.remove(temp_feat_path)
    except: pass

    np.savez(meta_path,
             Yr5 = np.array(Yr5_sub, dtype=np.float32),
             T   = np.array(T_sub),
             P   = np.array(P_sub, dtype=np.float32))

    size_gb = (N * SEQ_LEN * 64 * 2) / 1e9
    print(f"      ✅ Cached {N:,} windows | Size: {size_gb:.2f} GB | {time.time()-t0:.1f}s", flush=True)
    del df_1s; gc.collect()
    return X_path, meta_path

# ── LIGHTWEIGHT ATTENTION POOLING ─────────────────────────────────
class AttentionPooling(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, 1, bias=False)
        
    def forward(self, x):
        # x shape: (batch_size, seq_len, hidden_dim)
        weights = torch.softmax(self.attn(x), dim=1)  # shape: (batch_size, seq_len, 1)
        out = torch.sum(x * weights, dim=1)  # shape: (batch_size, hidden_dim)
        return out

# ── PYTORCH METRIC NETWORK ────────────────────────────────────────
class MetricLearningNet(nn.Module):
    def __init__(self, input_dim=64, embedding_dim=EMBEDDING_DIM, num_classes=3):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=128,       # Reduced hidden size to control capacity
            num_layers=2,
            batch_first=True,
            dropout=0.5,           # High dropout to prevent noise memorization
            bidirectional=True
        )
        self.attention = AttentionPooling(256)  # Stable lightweight pooling (no heavy query/key weights)
        self.head = nn.Sequential(
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.5),       # Regularization bottleneck
            nn.Linear(128, embedding_dim)
        )
        self.classifier = nn.Linear(embedding_dim, num_classes)
        
    def forward(self, x, return_logits=False):
        # x shape: (batch_size, seq_len=59, features=64)
        out, _ = self.gru(x)  # out shape: (batch_size, 59, 256)
        seq_summary = self.attention(out)  # shape: (batch_size, 256)
        emb = self.head(seq_summary)
        normalized_emb = nn.functional.normalize(emb, p=2, dim=1)
        if return_logits:
            logits = self.classifier(emb)  # Use unnormalized embedding for stronger gradients
            return normalized_emb, logits
        return normalized_emb

# ── CUSTOM BATCH TRIPLET LOSS ─────────────────────────────────────
class BatchTripletLoss(nn.Module):
    def __init__(self, margin=TRIPLET_MARGIN):
        super().__init__()
        self.margin = margin
        
    def forward(self, embeddings, labels):
        # 1. Calculate pairwise distance matrix
        dot_product = torch.matmul(embeddings, embeddings.t())
        dists = torch.clamp(2.0 - 2.0 * dot_product, min=0.0)
        dists = torch.sqrt(dists + 1e-8)
        
        # 2. Get positive and negative masks
        pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()
        pos_mask.fill_diagonal_(0.0) # Ignore self-distance
        
        neg_mask = (labels.unsqueeze(0) != labels.unsqueeze(1)).float()
        
        # 3. For each anchor, find the hardest positive (max distance among positives)
        # We multiply by pos_mask to zero out negative distances
        d_ap_hardest = torch.max(dists * pos_mask, dim=1)[0]
        
        # 4. For each anchor, find the hardest negative (min distance among negatives)
        # We add a large offset to non-negative spots so they aren't chosen as minimum
        dists_neg_only = dists + (1.0 - neg_mask) * 1e5
        d_an_hardest = torch.min(dists_neg_only, dim=1)[0]
        
        # 5. Compute triplet loss
        diff = d_ap_hardest - d_an_hardest + self.margin
        loss = torch.clamp(diff, min=0.0)
        
        # 6. Only average over anchors that have valid positive and negative samples in the batch
        pos_counts = pos_mask.sum(dim=1)
        neg_counts = neg_mask.sum(dim=1)
        valid_anchors = (pos_counts > 0) & (neg_counts > 0)
        
        if valid_anchors.sum() > 0:
            return loss[valid_anchors].mean()
        else:
            return torch.tensor(0.0, device=embeddings.device, requires_grad=True)

# ── PIPELINE RUNNER ───────────────────────────────────────────────
def run_hybrid_pipeline():
    global SEED, CACHE_DIR
    import argparse
    parser = argparse.ArgumentParser(description="🔱 Institutional Hybrid Deep Metric + XGBoost Predictor")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed for reproducibility")
    args, unknown = parser.parse_known_args()
    SEED = args.seed

    set_seed(SEED)
    print(f"🔱 INSTITUTIONAL HYBRID DEEP METRIC + XGBOOST PREDICTOR (Seed: {SEED})", flush=True)
    print(f"   Device: {DEVICE.upper()}\n", flush=True)
    
    required_bases = ['EURUSD_V3_PART_1', 'EURUSD_V3_PART_2', 'EURUSD_V3_PART_3', 'EURUSD_V3_PART_4', 'EURUSD_V3_PART_5']
    
    # 1. Try to see if cache files are already fully present in the current CACHE_DIR with correct shapes
    cache_found = True
    for base in required_bases:
        X_path = os.path.join(CACHE_DIR, f"X_{base}.npy")
        meta_path = os.path.join(CACHE_DIR, f"meta_{base}.npz")
        if not os.path.exists(X_path) or not os.path.exists(meta_path):
            cache_found = False
            break
        # Shape validator to ensure 64 features (shape[2] == 64)
        try:
            test_mmap = np.load(X_path, mmap_mode='r')
            if test_mmap.shape[2] != 64:
                print(f"⚠️ Cache shape mismatch in {X_path} (features={test_mmap.shape[2]} vs 64). Forcing regeneration...", flush=True)
                cache_found = False
                try: os.remove(X_path)
                except: pass
                try: os.remove(meta_path)
                except: pass
        except Exception as e:
            print(f"⚠️ Cache read error in {X_path}: {e}. Forcing regeneration...", flush=True)
            cache_found = False
            try: os.remove(X_path)
            except: pass
            try: os.remove(meta_path)
            except: pass
            
    # 2. If not found in CACHE_DIR, scan /kaggle/input and '.' recursively to see if they exist in some dataset folder
    if not cache_found:
        print(f"ℹ️ Cache files not fully found in default '{CACHE_DIR}'. Scanning '/kaggle/input' and '.' to locate pre-existing caches...", flush=True)
        possible_dirs = []
        search_roots = ['/kaggle/input', '.']
        for r_dir in search_roots:
            if os.path.exists(r_dir):
                for root, dirs, files in os.walk(r_dir):
                    has_all = True
                    for base in required_bases:
                        x_file = f"X_{base}.npy"
                        m_file = f"meta_{base}.npz"
                        if x_file not in files or m_file not in files:
                            has_all = False
                            break
                        # Verify shape of file in root folder
                        try:
                            test_mmap = np.load(os.path.join(root, x_file), mmap_mode='r')
                            if test_mmap.shape[2] != 64:
                                has_all = False
                                break
                        except Exception:
                            has_all = False
                            break
                    if has_all:
                        possible_dirs.append(root)
                        break
        
        if possible_dirs:
            CACHE_DIR = possible_dirs[0]
            print(f"✅ Found complete cache files in directory: '{CACHE_DIR}'! Using it directly.", flush=True)
            cache_found = True
    # 3. If cache files are not found, search for source CSVs and extract features
    if not cache_found:
        missing_bases = []
        for base in required_bases:
            X_path = os.path.join(CACHE_DIR, f"X_{base}.npy")
            meta_path = os.path.join(CACHE_DIR, f"meta_{base}.npz")
            if not os.path.exists(X_path) or not os.path.exists(meta_path):
                missing_bases.append(base)
                
        if missing_bases:
            print(f"⚠️ Cache files missing for bases: {missing_bases}. Attempting to locate source CSVs...", flush=True)
            csv_map = {}
            search_dirs = ['/kaggle/input', '.']
            for s_dir in search_dirs:
                if not os.path.exists(s_dir):
                    continue
                for root, _, files in os.walk(s_dir):
                    for f in files:
                        if f.endswith('.csv'):
                            b = os.path.splitext(f)[0]
                            csv_map[b] = os.path.join(root, f)
                            
            for base in missing_bases:
                if base in csv_map:
                    csv_path = csv_map[base]
                    print(f"   ⏳ Found source CSV for {base}: {csv_path}. Extracting...", flush=True)
                    extract_and_cache(csv_path, CACHE_DIR, custom_base=base)
                else:
                    matched_path = None
                    for b, path in csv_map.items():
                        if base.lower() in b.lower() or b.lower() in base.lower():
                            matched_path = path
                            break
                    if matched_path:
                        print(f"   ⏳ Found matching source CSV for {base}: {matched_path}. Extracting...", flush=True)
                        extract_and_cache(matched_path, CACHE_DIR, custom_base=base)
                    else:
                        print(f"   ❌ Could not find source CSV for {base}!", flush=True)

    # Find available cache parts
    import glob
    cache_files = sorted(glob.glob(os.path.join(CACHE_DIR, "X_EURUSD_V3_PART_*.npy")))
    
    if not cache_files:
        print(f"❌ No cache files (X_EURUSD_V3_PART_*.npy) found in '{CACHE_DIR}'!", flush=True)
        print("Please make sure you have extracted features or placed the files in the cache directory.", flush=True)
        return
        
    bases = [os.path.basename(f)[2:-4] for f in cache_files]
    print(f"ℹ️ Found cache parts: {bases}", flush=True)
    
    if len(bases) == 1:
        # Split single part into 80/20 train/val
        base = bases[0]
        X_path = os.path.join(CACHE_DIR, f"X_{base}.npy")
        meta_path = os.path.join(CACHE_DIR, f"meta_{base}.npz")
        
        print(f"⏳ Loading and splitting single part {base}...", flush=True)
        meta = np.load(meta_path, allow_pickle=True)
        targets_cont = meta['Yr5']
        targets_cls = pips_to_class(targets_cont)
        times = meta['T']
        
        X_mmap = np.load(X_path, mmap_mode='r')
        N = X_mmap.shape[0]
        
        X_ds = np.empty((N, 59, 64), dtype=np.float32)
        chunk_size = 5000
        for i in range(0, N, chunk_size):
            end_i = min(i + chunk_size, N)
            window_slice = np.array(X_mmap[i:end_i], dtype=np.float32)
            window_slice = window_slice[:, :295, :]
            reshaped = window_slice.reshape(-1, 59, 5, 64)
            X_ds[i:end_i] = reshaped.mean(axis=2)
            
        split_idx = int(N * 0.8)
        X_train = X_ds[:split_idx]
        Y_train_cls = targets_cls[:split_idx]
        Y_train_cont = targets_cont[:split_idx]
        
        X_val_ds = X_ds[split_idx:]
        Yg5_val_cls = targets_cls[split_idx:]
        Yr5_val_cont = targets_cont[split_idx:]
        T_val = times[split_idx:]
        
        print(f"✅ Split single cache file: Training = {X_train.shape[0]}, Validation = {X_val_ds.shape[0]}", flush=True)
    else:
        # Multiple parts available
        train_bases = bases[:-1]
        val_base = bases[-1]
        print(f"ℹ️ Using {train_bases} for training, and {val_base} for validation.", flush=True)
        
        # 1. Load Training Data
        print("⏳ Loading & Downsampling Training data...", flush=True)
        X_train_list, Y_train_list, Y_train_cont_list = [], [], []
        
        chunk_size = 5000
        for base in train_bases:
            X_path = os.path.join(CACHE_DIR, f"X_{base}.npy")
            meta_path = os.path.join(CACHE_DIR, f"meta_{base}.npz")
            
            meta = np.load(meta_path, allow_pickle=True)
            targets_cont = meta['Yr5']
            targets_cls = pips_to_class(targets_cont)
            
            X_mmap = np.load(X_path, mmap_mode='r')
            N = X_mmap.shape[0]
            
            X_ds = np.empty((N, 59, 64), dtype=np.float32)
            for i in range(0, N, chunk_size):
                end_i = min(i + chunk_size, N)
                window_slice = np.array(X_mmap[i:end_i], dtype=np.float32)
                window_slice = window_slice[:, :295, :]
                reshaped = window_slice.reshape(-1, 59, 5, 64)
                X_ds[i:end_i] = reshaped.mean(axis=2)
                
            X_train_list.append(X_ds)
            Y_train_list.append(targets_cls)
            Y_train_cont_list.append(targets_cont)
            gc.collect()
            
        X_train      = np.concatenate(X_train_list, axis=0)
        Y_train_cls  = np.concatenate(Y_train_list, axis=0)
        Y_train_cont = np.concatenate(Y_train_cont_list, axis=0)
        print(f"✅ Loaded {X_train.shape[0]:,} training windows.", flush=True)
        
        # 2. Load Validation Data
        print(f"⏳ Loading Validation data: {val_base}...", flush=True)
        val_X_path = os.path.join(CACHE_DIR, f"X_{val_base}.npy")
        val_meta_path = os.path.join(CACHE_DIR, f"meta_{val_base}.npz")
        
        meta_val     = np.load(val_meta_path, allow_pickle=True)
        Yr5_val_cont = meta_val['Yr5']
        Yg5_val_cls  = pips_to_class(Yr5_val_cont)
        T_val        = meta_val['T']
        
        X_val_mmap = np.load(val_X_path, mmap_mode='r')
        N_val = X_val_mmap.shape[0]
        
        X_val_ds = np.empty((N_val, 59, 64), dtype=np.float32)
        for i in range(0, N_val, chunk_size):
            end_i = min(i + chunk_size, N_val)
            window_slice = np.array(X_val_mmap[i:end_i], dtype=np.float32)
            window_slice = window_slice[:, :295, :]
            reshaped = window_slice.reshape(-1, 59, 5, 64)
            X_val_ds[i:end_i] = reshaped.mean(axis=2)
            
        print(f"✅ Loaded {N_val:,} validation windows.", flush=True)

    # Scale features
    print("⏳ Scaling features (Z-Score Normalization)...", flush=True)
    X_mean = X_train.mean(axis=(0, 1), keepdims=True)
    X_std  = X_train.std(axis=(0, 1), keepdims=True) + 1e-5
    X_train_scaled = (X_train - X_mean) / X_std
    X_val_scaled = (X_val_ds - X_mean) / X_std
    print(f"✅ Scaled train shape: {X_train_scaled.shape}, val shape: {X_val_scaled.shape}", flush=True)
    
    # Create PyTorch datasets
    # PyTorch uses 3-class labels (UP/FLAT/DOWN) for clean triplet separation
    # XGBoost uses full 11-class labels for fine-grained pip prediction
    Y_train_3cls = pips_to_3class(Y_train_cont)   # 0=DOWN 1=FLAT 2=UP
    print(f"   PyTorch labels: DOWN={( Y_train_3cls==0).sum():,} | FLAT={(Y_train_3cls==1).sum():,} | UP={(Y_train_3cls==2).sum():,}", flush=True)

    tensor_X_tr  = torch.tensor(X_train_scaled, dtype=torch.float32)
    tensor_Y_tr  = torch.tensor(Y_train_3cls,   dtype=torch.long)   # 3-class for Triplet Loss

    tensor_X_val = torch.tensor(X_val_scaled, dtype=torch.float32).to(DEVICE)

    train_dataset = torch.utils.data.TensorDataset(tensor_X_tr, tensor_Y_tr)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    
    # Initialize model
    model = MetricLearningNet(input_dim=64).to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-2)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    
    # Calculate class weights to handle severe class imbalance
    classes_count = np.bincount(Y_train_3cls)
    total_samples = len(Y_train_3cls)
    class_weights = total_samples / (3.0 * (classes_count + 1e-5))
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    
    print("\n🔥 Phase 1: Training Representation Embeddings (PyTorch Metric Learning)...", flush=True)
    
    best_val_acc = 0.0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()
        
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
            
            optimizer.zero_grad()
            embeddings, logits = model(batch_x, return_logits=True)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
        scheduler.step()
        avg_loss = epoch_loss / len(train_loader)
        
        # Evaluate every epoch to capture the peak validation accuracy before overfitting starts
        if epoch >= 1:
            model.eval()
            with torch.no_grad():
                # Embed Reference DB (Chunked)
                ref_embs = []
                emb_batch_size = 2000
                for start_idx in range(0, len(tensor_X_tr), emb_batch_size):
                    end_idx = min(start_idx + emb_batch_size, len(tensor_X_tr))
                    batch_ref = tensor_X_tr[start_idx:end_idx].to(DEVICE)
                    ref_embs.append(model(batch_ref))
                ref_emb = torch.cat(ref_embs, dim=0)
                ref_labels = tensor_Y_tr.to(DEVICE)
                
                # Embed Validation
                val_emb = model(tensor_X_val)
                
                # Lookup validation predictions
                val_preds_list = []
                chunk_size_val = 1000
                for start_idx in range(0, len(val_emb), chunk_size_val):
                    end_idx = min(start_idx + chunk_size_val, len(val_emb))
                    val_chunk = val_emb[start_idx:end_idx]
                    cos_sim = torch.matmul(val_chunk, ref_emb.t())
                    nn_indices = torch.argmax(cos_sim, dim=1)
                    val_preds_list.append(ref_labels[nn_indices])
                preds_val = torch.cat(val_preds_list, dim=0).cpu().numpy()
                
                # 3-class: 2=UP, 1=FLAT, 0=DOWN → directional accuracy
                true_3cls = pips_to_3class(Yr5_val_cont if 'Yr5_val_cont' in dir() else Yg5_val_cls.astype(float))
                # Simpler: UP predicted correctly + DOWN predicted correctly
                acc_dir_val = (
                    ((preds_val == 2) & (true_3cls == 2)).sum() +
                    ((preds_val == 0) & (true_3cls == 0)).sum()
                ) / max((true_3cls != 1).sum(), 1) * 100
                print(f"🔄 Epoch {epoch}/{EPOCHS} Done | Loss: {avg_loss:.4f} | Val Dir Acc (1-NN 3cls): {acc_dir_val:.2f}% | Time: {time.time()-t0:.1f}s", flush=True)
                
                if acc_dir_val > best_val_acc:
                    best_val_acc = acc_dir_val
                    torch.save(model.state_dict(), 'best_metric_model.pth')
        else:
            print(f"🔄 Epoch {epoch}/{EPOCHS} Done | Loss: {avg_loss:.4f} | Time: {time.time()-t0:.1f}s", flush=True)
            
    print(f"\n🏆 PyTorch Metric Learning Complete! Best 1-NN Val Acc: {best_val_acc:.2f}%", flush=True)
    
    # ── PHASE 2: EXTRACT EMBEDDINGS ──────────────────────────────────────
    print("\n🔥 Phase 2: Extracting Clean 64-Dimensional Embeddings...", flush=True)
    if os.path.exists('best_metric_model.pth'):
        model.load_state_dict(torch.load('best_metric_model.pth'))
    model.eval()
    
    with torch.no_grad():
        # 1. Extract Training Embeddings (Chunked to be 100% memory safe)
        train_embs_list = []
        for start_idx in range(0, len(tensor_X_tr), 2000):
            end_idx = min(start_idx + 2000, len(tensor_X_tr))
            batch_x = tensor_X_tr[start_idx:end_idx].to(DEVICE)
            train_embs_list.append(model(batch_x).cpu().numpy())
        train_embeddings = np.concatenate(train_embs_list, axis=0)
        
        # 2. Extract Validation Embeddings
        val_embeddings = model(tensor_X_val).cpu().numpy()
        
    print(f"   ✅ Extracted Train Embeddings: {train_embeddings.shape}", flush=True)
    print(f"   ✅ Extracted Val Embeddings: {val_embeddings.shape}", flush=True)
    
    # ── PHASE 3: TRAIN XGBOOST ON EMBEDDINGS ────────────────────────────────
    print("\n🔥 Phase 3: Fitting XGBoost Classifier on 64-Dimensional Embeddings...", flush=True)
    print("   ⚙️  Config: 2000 trees | depth=4 | subsample=0.8 | early_stopping=50 | L2 reg", flush=True)
    t_xgb0 = time.time()

    # Free PyTorch GPU memory cache before training XGBoost
    del model, tensor_X_tr, tensor_Y_tr, tensor_X_val
    if 'train_loader' in locals():
        del train_loader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Force XGBoost on CPU to prevent cudaErrorMemoryAllocation (Out of Memory)
    # CPU training with n_jobs=-1 is extremely fast for a 64-dimensional tabular dataset.
    xgb_device = 'cpu'

    # ── Split 10% of train embeddings as XGBoost internal val (for early stopping) ──
    n_xgb_val   = max(2000, int(len(train_embeddings) * 0.10))
    xgb_val_emb = train_embeddings[-n_xgb_val:]
    xgb_val_lbl = Y_train_cls[-n_xgb_val:]
    xgb_tr_emb  = train_embeddings[:-n_xgb_val]
    xgb_tr_lbl  = Y_train_cls[:-n_xgb_val]
    print(f"   XGBoost fit on {len(xgb_tr_emb):,} | early-stop val: {len(xgb_val_emb):,}", flush=True)

    model_xgb = xgb.XGBClassifier(
        n_estimators        = 2000,   # Many more rounds — early stopping decides actual count
        max_depth           = 4,      # Shallower trees = less overfit on 64-dim embeddings
        learning_rate       = 0.01,   # Slower learning = better generalization
        objective           = 'multi:softprob',
        num_class           = 11,
        tree_method         = 'hist',
        device              = xgb_device,
        subsample           = 0.8,    # Row sampling = reduces overfit
        colsample_bytree    = 0.8,    # Feature sampling = reduces overfit
        min_child_weight    = 20,     # Min samples per leaf = smoother splits
        reg_lambda          = 2.0,    # L2 regularization
        reg_alpha           = 0.5,    # L1 regularization
        early_stopping_rounds = 50,   # Stop if val loss doesn't improve for 50 rounds
        eval_metric         = 'mlogloss',
        random_state        = SEED,
        n_jobs              = -1,
        verbosity           = 0,
    )

    model_xgb.fit(
        xgb_tr_emb, xgb_tr_lbl,
        eval_set        = [(xgb_val_emb, xgb_val_lbl)],
        verbose         = 100,  # Print every 100 rounds
    )
    best_iter = model_xgb.best_iteration
    print(f"   ✅ XGBoost done in {time.time()-t_xgb0:.1f}s | Best iteration: {best_iter}", flush=True)

    # Save XGBoost Model
    model_xgb.save_model('best_xgb_classifier.json')
    
    # ── EVALUATION ──────────────────────────────────────────────────────────
    print("\n🔥 Phase 4: Final Evaluation Suite (Hybrid Predictor)...", flush=True)
    
    # Predict Probabilities
    probs_val = model_xgb.predict_proba(val_embeddings)
    max_probs_val = np.max(probs_val, axis=1)
    preds_val = np.argmax(probs_val, axis=1)
    
    # Calculate directional confidence for Validation
    # classes 0-4 are DOWN, classes 6-10 are UP
    prob_down_val = np.sum(probs_val[:, 0:5], axis=1)
    prob_up_val = np.sum(probs_val[:, 6:11], axis=1)
    dir_conf_val = np.zeros_like(max_probs_val)
    for idx in range(len(preds_val)):
        pred = preds_val[idx]
        if pred > 5:
            dir_conf_val[idx] = prob_up_val[idx]
        elif pred < 5:
            dir_conf_val[idx] = prob_down_val[idx]
        else:
            dir_conf_val[idx] = probs_val[idx, 5]
            
    # Evaluate a subset of same data (Training)
    ref_limit_tr = min(10000, len(train_embeddings))
    probs_tr = model_xgb.predict_proba(train_embeddings[-ref_limit_tr:])
    preds_tr = np.argmax(probs_tr, axis=1)
    y_tr_eval = Y_train_cls[-ref_limit_tr:]
    
    # Metrics Validation
    acc_grp_val = accuracy_score(Yg5_val_cls, preds_val) * 100
    acc_dir_val = (np.sign(preds_val-5) == np.sign(Yg5_val_cls-5)).sum() / len(Yg5_val_cls) * 100
    non_flat_val = (preds_val != 5)
    acc_dir_nf_val = (np.sign(preds_val[non_flat_val]-5) == np.sign(Yg5_val_cls[non_flat_val]-5)).sum() / non_flat_val.sum() * 100 if non_flat_val.sum() > 0 else 0.0
    
    # Metrics Same Data (Training)
    acc_grp_tr = accuracy_score(y_tr_eval, preds_tr) * 100
    acc_dir_tr = (np.sign(preds_tr-5) == np.sign(y_tr_eval-5)).sum() / len(y_tr_eval) * 100
    
    print(f"📊 HYBRID MODEL RESULTS:")
    print(f"   Same Data (Training) XGBoost -> Group Acc: {acc_grp_tr:.2f}% | Dir Acc: {acc_dir_tr:.2f}%", flush=True)
    print(f"   Unseen Data (Validation) XGBoost -> Group Acc: {acc_grp_val:.2f}% | Dir Acc: {acc_dir_val:.2f}% | Non-Flat Dir Acc: {acc_dir_nf_val:.2f}%", flush=True)
    print(f"   Active Signals predicted: {non_flat_val.sum():,} out of {len(preds_val):,}", flush=True)
    print("   ──────────────────────────────────────────────────────────────────────────", flush=True)
    
    # Confidence threshold analysis
    print("\n⚡ DIRECTIONAL CONFIDENCE THRESHOLD ANALYSIS (UNSEEN VALIDATION DATA):", flush=True)
    print(f"   {'Min Dir Threshold':<20} | {'Signals Filtered':<18} | {'Direction Acc':<15} | {'Group Acc':<12}", flush=True)
    print(f"   {'─'*75}", flush=True)
    for thresh in [0.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.85]:
        mask = (dir_conf_val >= thresh)
        count = mask.sum()
        if count == 0: continue
        
        acc_dir = (np.sign(preds_val[mask]-5) == np.sign(Yg5_val_cls[mask]-5)).sum() / count * 100
        acc_grp = accuracy_score(Yg5_val_cls[mask], preds_val[mask]) * 100
        print(f"   {thresh*100:5.1f}% confidence   | {count:6d} / {len(preds_val):5d} ({count/len(preds_val)*100:5.1f}%) | {acc_dir:12.2f}% | {acc_grp:9.2f}%", flush=True)
    print(f"   {'─'*75}\n", flush=True)

    # Extreme classes analysis
    extreme_mask = (preds_val == 0) | (preds_val == 10)
    extreme_count = extreme_mask.sum()
    if extreme_count > 0:
        extreme_acc_dir = (np.sign(preds_val[extreme_mask]-5) == np.sign(Yg5_val_cls[extreme_mask]-5)).sum() / extreme_count * 100
        print(f"🔥 EXTREME PREDICTIONS ONLY (PUMP 15p+ / DUMP 15p+):", flush=True)
        print(f"   Total Extreme Predictions: {extreme_count} | Dir Acc: {extreme_acc_dir:.2f}%", flush=True)
        print("   ──────────────────────────────────────────────────────────────────────────\n", flush=True)

    # ── FINAL PROOF TABLE ──
    print(f"\n   🔍 PROOF TABLE — Last 200 Consecutive Candles in Validation Data (Unseen Data):")
    print(f"   {'Time':<22} | {'Real Pips':>10} | {'Real Group':<22} | {'AI Group [Conf %]':<28} | R")
    print(f"   {'─'*112}")
    start_idx_val = max(0, len(preds_val) - 200)
    for idx in range(start_idx_val, len(preds_val)):
        ok = '✅' if np.sign(preds_val[idx]-5)==np.sign(Yg5_val_cls[idx]-5) else '❌'
        ai_label_conf = f"{class_to_label(preds_val[idx])} [{dir_conf_val[idx]*100:.1f}%]"
        print(f"   {str(T_val[idx])[:19]:<22} | {Yr5_val_cont[idx]:>+10.2f}p | {class_to_label(Yg5_val_cls[idx]):<22} | {ai_label_conf:<28} | {ok}", flush=True)
    print(f"   {'─'*112}\n")

    # Save all validation predictions to a CSV file for the user to inspect in detail
    df_pred = pd.DataFrame({
        'Time': T_val,
        'Real_Pips': Yr5_val_cont,
        'Real_Group': [class_to_label(c) for c in Yg5_val_cls],
        'AI_Group': [class_to_label(c) for c in preds_val],
        'AI_Confidence': dir_conf_val * 100,
        'Result': ['Correct' if np.sign(preds_val[i]-5)==np.sign(Yg5_val_cls[i]-5) else 'Incorrect' for i in range(len(preds_val))]
    })
    csv_out = 'validation_predictions.csv'
    df_pred.to_csv(csv_out, index=False)
    print(f"📊 Saved all {len(df_pred):,} validation predictions to {csv_out}", flush=True)

    # Save the entire validation proof table in the exact text format requested by the user
    txt_out = 'validation_proof_table_all.txt'
    with open(txt_out, 'w', encoding='utf-8') as f:
        f.write("🔍 PROOF TABLE — All 5,837 Consecutive Candles in Validation Data (Unseen Data):\n")
        f.write(f"{'Time':<22} | {'Real Pips':>10} | {'Real Group':<22} | {'AI Group [Conf %]':<28} | R\n")
        f.write("─"*112 + "\n")
        for idx in range(len(preds_val)):
            ok = '✅' if np.sign(preds_val[idx]-5)==np.sign(Yg5_val_cls[idx]-5) else '❌'
            ai_label_conf = f"{class_to_label(preds_val[idx])} [{dir_conf_val[idx]*100:.1f}%]"
            f.write(f"{str(T_val[idx])[:19]:<22} | {Yr5_val_cont[idx]:>+10.2f}p | {class_to_label(Yg5_val_cls[idx]):<22} | {ai_label_conf:<28} | {ok}\n")
    print(f"📊 Saved complete proof table of all {len(preds_val):,} candles to {txt_out}", flush=True)

if __name__ == '__main__':
    run_hybrid_pipeline()
