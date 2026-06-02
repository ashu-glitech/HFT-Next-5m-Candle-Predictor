import numpy as np
import os, time, gc
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score
from sklearn.ensemble import IsolationForest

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
EMBEDDING_DIM        = 64     # 64-dim embeddings per expert
EPOCHS               = 30     # Fast and optimized pre-training
LEARNING_RATE        = 0.001
DEVICE               = 'cuda' if torch.cuda.is_available() else 'cpu'
SEED                 = 42

def pips_to_3class(pips):
    classes = np.ones_like(pips, dtype=np.int64)   # default FLAT (1)
    classes[pips >  1.0] = 2   # UP
    classes[pips < -1.0] = 0   # DOWN
    return classes

def pips_to_class(pips):
    if isinstance(pips, np.ndarray):
        classes = np.full_like(pips, 5, dtype=np.int64) # Default to Flat (Class 5)
        classes[(pips >= 1.0) & (pips < 3.0)] = 6
        classes[(pips >= 3.0) & (pips < 6.0)] = 7
        classes[(pips >= 6.0) & (pips < 10.0)] = 8
        classes[(pips >= 10.0) & (pips < 15.0)] = 9
        classes[pips >= 15.0] = 10
        classes[(pips <= -1.0) & (pips > -3.0)] = 4
        classes[(pips <= -3.0) & (pips > -6.0)] = 3
        classes[(pips <= -6.0) & (pips > -10.0)] = 2
        classes[(pips <= -10.0) & (pips > -15.0)] = 1
        classes[pips <= -15.0] = 0
        return classes
    else:
        if abs(pips) < 1.0: return 5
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
    labels = {
        5: "Flat (<1p)",
        6: "PUMP (1-3p)", 7: "PUMP (3-6p)", 8: "PUMP (6-10p)", 9: "PUMP (10-15p)", 10: "PUMP (15p+)",
        4: "DUMP (1-3p)", 3: "DUMP (3-6p)", 2: "DUMP (6-10p)", 1: "DUMP (10-15p)", 0: "DUMP (15p+)"
    }
    return labels.get(c, "Unknown")

# ── FEATURE EXTRACTION (Same clean stationary logic) ────────────────
def extract_and_cache(path, cache_dir, custom_base=None):
    os.makedirs(cache_dir, exist_ok=True)
    base      = custom_base if custom_base else os.path.splitext(os.path.basename(path))[0]
    X_path    = os.path.join(cache_dir, f"X_{base}.npy")
    meta_path = os.path.join(cache_dir, f"meta_{base}.npz")
    temp_feat_path = os.path.join(cache_dir, f"temp_feat_{base}.npy")

    if os.path.exists(X_path) and os.path.exists(meta_path):
        return X_path, meta_path

    t0 = time.time()
    gc.collect()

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
        
        chunk.set_index('dt', inplace=True); chunk.sort_index(inplace=True)
        chunk['dt_var'] = chunk.index.to_series().diff().dt.total_seconds().fillna(0).values
        
        c_1s = chunk.resample('1s').agg({
            'mid': 'last', 'spread': 'mean', 'ofi': 'sum', 'bid_vol': 'sum', 'ask_vol': 'sum', 'dt_var': 'var'
        }).rename(columns={
            'mid': 'mid_last', 'spread': 'spread_mean', 'ofi': 'ofi_sum', 'bid_vol': 'bid_vol_sum', 'ask_vol': 'ask_vol_sum'
        }).astype(np.float32)
        
        chunk_list.append(c_1s)
        del chunk, c_1s; gc.collect()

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
    
    # 57. VWAP Gravity
    cum_vol = (df_1s['bid_vol_sum'] + df_1s['ask_vol_sum']).cumsum()
    cum_pv = (df_1s['mid_last'] * (df_1s['bid_vol_sum'] + df_1s['ask_vol_sum'])).cumsum()
    vwap = cum_pv / (cum_vol + 1e-5)
    vwap_std = df_1s['mid_last'].rolling(100, min_periods=1).std().fillna(1e-5)
    feat_np[:, 57] = ((df_1s['mid_last'] - vwap) / (vwap_std + 1e-5)).astype(np.float32)
    
    # 58. CVD Divergence
    vol_delta = df_1s['bid_vol_sum'] - df_1s['ask_vol_sum']
    cvd = vol_delta.cumsum()
    feat_np[:, 58] = (df_1s['mid_last'].diff(5).fillna(0) * cvd.diff(5).fillna(0)).astype(np.float32)
    
    # 59. Shannon Entropy
    sd = (np.sign(v1_sum) == np.sign(v1_sum.shift(1))).astype(np.float32)
    sig_cons = sd.rolling(15, min_periods=1).mean().fillna(0)
    feat_np[:, 59] = (np.log1p(vol_20) * (1.0 - np.abs(sig_cons))).astype(np.float32)
    
    # 60. Micro-Price
    bid_p_approx = df_1s['mid_last'] - (df_1s['spread_mean'] / 200000.0)
    ask_p_approx = df_1s['mid_last'] + (df_1s['spread_mean'] / 200000.0)
    micro_price = (df_1s['ask_vol_sum'] * bid_p_approx + df_1s['bid_vol_sum'] * ask_p_approx) / (df_1s['bid_vol_sum'] + df_1s['ask_vol_sum'] + 1e-5)
    no_vol = (df_1s['bid_vol_sum'] + df_1s['ask_vol_sum']) == 0
    micro_price[no_vol] = df_1s['mid_last'][no_vol]
    feat_np[:, 60] = ((micro_price - df_1s['mid_last']) * 100000).astype(np.float32)
    
    # 61. Hawkes Process Intensity
    feat_np[:, 61] = (1.0 / (df_1s['dt_var'].rolling(15, min_periods=1).mean().fillna(0) + 1e-5)).astype(np.float32)
    
    # 62. OFI Acceleration
    feat_np[:, 62] = df_1s['ofi_sum'].diff(5).fillna(0).astype(np.float32)
    
    # 63. Volatility Squeeze
    long_term_vol = v1_sum.rolling(100, min_periods=1).std().fillna(1e-5)
    feat_np[:, 63] = (vol_20 / (long_term_vol + 1e-5)).astype(np.float32)

    feat_np.flush()
    del v1_sum, total_vol, vol_20, mean_100, std_100, high_100, low_100
    del feat_0, feat_1, feat_2, feat_7, bv, sv, sd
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
    del df_1s; gc.collect()
    return X_path, meta_path

# ── EXPERT 1: THE BRAIN (GRU + ATTENTION) ──────────────────────────
class AttentionPooling(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, 1, bias=False)
    def forward(self, x):
        weights = torch.softmax(self.attn(x), dim=1)
        out = torch.sum(x * weights, dim=1)
        return out

class BrainSpecialistNet(nn.Module):
    def __init__(self, input_dim=64, embedding_dim=EMBEDDING_DIM, num_classes=3):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim, hidden_size=128, num_layers=2,
            batch_first=True, dropout=0.5, bidirectional=True
        )
        self.attention = AttentionPooling(256)
        self.head = nn.Sequential(
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(128, embedding_dim)
        )
        self.classifier = nn.Linear(embedding_dim, num_classes)
        
    def forward(self, x, return_logits=False):
        out, _ = self.gru(x)
        seq_summary = self.attention(out)
        emb = self.head(seq_summary)
        normalized_emb = nn.functional.normalize(emb, p=2, dim=1)
        if return_logits:
            logits = self.classifier(emb)
            return normalized_emb, logits
        return normalized_emb

# ── EXPERT 2: THE EYE (1D TCN / CNN WAVEFORM SPECS) ────────────────
class EyeSpecialistNet(nn.Module):
    def __init__(self, input_dim=64, embedding_dim=EMBEDDING_DIM, num_classes=3):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels=input_dim, out_channels=128, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(in_channels=128, out_channels=256, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.head = nn.Sequential(
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(128, embedding_dim)
        )
        self.classifier = nn.Linear(embedding_dim, num_classes)
        
    def forward(self, x, return_logits=False):
        x_t = x.transpose(1, 2)
        c1 = torch.nn.functional.gelu(self.conv1(x_t))
        c2 = torch.nn.functional.gelu(self.conv2(c1))
        pooled = self.pool(c2).squeeze(2)
        emb = self.head(pooled)
        normalized_emb = nn.functional.normalize(emb, p=2, dim=1)
        if return_logits:
            logits = self.classifier(emb)
            return normalized_emb, logits
        return normalized_emb

# ── PIPELINE RUNNER ───────────────────────────────────────────────
def run_specialist_ensemble():
    global CACHE_DIR
    set_seed(SEED)
    print("🔱 INSTITUTIONAL SPECIALIST 'DOCTORS' PANEL ENSEMBLE PIPELINE", flush=True)
    print(f"   Device: {DEVICE.upper()}\n", flush=True)
    
    required_bases = ['EURUSD_V3_PART_1', 'EURUSD_V3_PART_2', 'EURUSD_V3_PART_3', 'EURUSD_V3_PART_4', 'EURUSD_V3_PART_5']
    
    cache_found = True
    for base in required_bases:
        X_path = os.path.join(CACHE_DIR, f"X_{base}.npy")
        meta_path = os.path.join(CACHE_DIR, f"meta_{base}.npz")
        if not os.path.exists(X_path) or not os.path.exists(meta_path):
            cache_found = False
            break
            
    if not cache_found:
        print(f"ℹ️ Cache files not found in '{CACHE_DIR}'. Scanning '/kaggle/input'...", flush=True)
        possible_dirs = []
        for root, _, files in os.walk('/kaggle/input'):
            has_all = True
            for base in required_bases:
                if f"X_{base}.npy" not in files or f"meta_{base}.npz" not in files:
                    has_all = False; break
            if has_all:
                possible_dirs.append(root); break
        if possible_dirs:
            CACHE_DIR = possible_dirs[0]
            print(f"✅ Found cache in: '{CACHE_DIR}'", flush=True)
            cache_found = True

    if not cache_found:
        csv_map = {}
        for root, _, files in os.walk('/kaggle/input'):
            for f in files:
                if f.endswith('.csv'):
                    b = os.path.splitext(f)[0]
                    csv_map[b] = os.path.join(root, f)
        for base in required_bases:
            if base in csv_map:
                print(f"   ⏳ Extracting {base} from CSV...", flush=True)
                extract_and_cache(csv_map[base], CACHE_DIR, custom_base=base)

    import glob
    cache_files = sorted(glob.glob(os.path.join(CACHE_DIR, "X_EURUSD_V3_PART_*.npy")))
    bases = [os.path.basename(f)[2:-4] for f in cache_files]
    
    if len(bases) == 1:
        base = bases[0]
        meta = np.load(os.path.join(CACHE_DIR, f"meta_{base}.npz"), allow_pickle=True)
        targets_cont = meta['Yr5']
        targets_cls = pips_to_class(targets_cont)
        times = meta['T']
        X_mmap = np.load(os.path.join(CACHE_DIR, f"X_{base}.npy"), mmap_mode='r')
        N = X_mmap.shape[0]
        
        X_ds = np.empty((N, 59, 64), dtype=np.float32)
        chunk_size = 5000
        for i in range(0, N, chunk_size):
            end_i = min(i + chunk_size, N)
            window_slice = np.array(X_mmap[i:end_i], dtype=np.float32)
            window_slice = window_slice[:, :295, :]
            X_ds[i:end_i] = window_slice.reshape(-1, 59, 5, 64).mean(axis=2)
            
        split_idx = int(N * 0.8)
        X_train = X_ds[:split_idx]; Y_train_cls = targets_cls[:split_idx]; Y_train_cont = targets_cont[:split_idx]
        X_val_ds = X_ds[split_idx:]; Yg5_val_cls = targets_cls[split_idx:]; Yr5_val_cont = targets_cont[split_idx:]; T_val = times[split_idx:]
    else:
        train_bases = bases[:-1]; val_base = bases[-1]
        print(f"ℹ️ Training parts: {train_bases} | Val part: {val_base}", flush=True)
        
        X_train_list, Y_train_list, Y_train_cont_list = [], [], []
        chunk_size = 5000
        for base in train_bases:
            meta = np.load(os.path.join(CACHE_DIR, f"meta_{base}.npz"), allow_pickle=True)
            targets_cont = meta['Yr5']
            targets_cls = pips_to_class(targets_cont)
            X_mmap = np.load(os.path.join(CACHE_DIR, f"X_{base}.npy"), mmap_mode='r')
            N = X_mmap.shape[0]
            
            X_ds = np.empty((N, 59, 64), dtype=np.float32)
            for i in range(0, N, chunk_size):
                end_i = min(i + chunk_size, N)
                window_slice = np.array(X_mmap[i:end_i], dtype=np.float32)
                window_slice = window_slice[:, :295, :]
                X_ds[i:end_i] = window_slice.reshape(-1, 59, 5, 64).mean(axis=2)
            X_train_list.append(X_ds); Y_train_list.append(targets_cls); Y_train_cont_list.append(targets_cont)
            
        X_train = np.concatenate(X_train_list, axis=0)
        Y_train_cls = np.concatenate(Y_train_list, axis=0)
        Y_train_cont = np.concatenate(Y_train_cont_list, axis=0)
        
        meta_val = np.load(os.path.join(CACHE_DIR, f"meta_{val_base}.npz"), allow_pickle=True)
        Yr5_val_cont = meta_val['Yr5']; Yg5_val_cls = pips_to_class(Yr5_val_cont); T_val = meta_val['T']
        X_val_mmap = np.load(os.path.join(CACHE_DIR, f"X_{val_base}.npy"), mmap_mode='r')
        N_val = X_val_mmap.shape[0]
        X_val_ds = np.empty((N_val, 59, 64), dtype=np.float32)
        for i in range(0, N_val, chunk_size):
            end_i = min(i + chunk_size, N_val)
            window_slice = np.array(X_val_mmap[i:end_i], dtype=np.float32)
            window_slice = window_slice[:, :295, :]
            X_val_ds[i:end_i] = window_slice.reshape(-1, 59, 5, 64).mean(axis=2)

    X_mean = X_train.mean(axis=(0, 1), keepdims=True)
    X_std  = X_train.std(axis=(0, 1), keepdims=True) + 1e-5
    X_train_scaled = (X_train - X_mean) / X_std
    X_val_scaled = (X_val_ds - X_mean) / X_std
    
    Y_train_3cls = pips_to_3class(Y_train_cont)
    classes_count = np.bincount(Y_train_3cls)
    class_weights = len(Y_train_3cls) / (3.0 * (classes_count + 1e-5))
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    
    tensor_X_tr  = torch.tensor(X_train_scaled, dtype=torch.float32)
    tensor_Y_tr  = torch.tensor(Y_train_3cls,   dtype=torch.long)
    tensor_X_val = torch.tensor(X_val_scaled, dtype=torch.float32).to(DEVICE)
    
    train_dataset = torch.utils.data.TensorDataset(tensor_X_tr, tensor_Y_tr)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    
    # ── 1. TRAIN EXPERT 1: THE BRAIN (GRU + Attention) ──────────────────
    print("\n🔥 Training Expert 1: The Brain (GRU + Attention)...", flush=True)
    model_brain = BrainSpecialistNet(input_dim=64).to(DEVICE)
    opt_brain = optim.AdamW(model_brain.parameters(), lr=LEARNING_RATE, weight_decay=1e-2)
    sch_brain = optim.lr_scheduler.CosineAnnealingLR(opt_brain, T_max=EPOCHS)
    
    best_brain_acc = 0.0
    for epoch in range(1, EPOCHS + 1):
        model_brain.train()
        loss_val = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            opt_brain.zero_grad()
            _, logits = model_brain(bx, return_logits=True)
            loss = criterion(logits, by)
            loss.backward()
            opt_brain.step()
            loss_val += loss.item()
        sch_brain.step()
        
        if epoch % 5 == 0 or epoch == EPOCHS:
            model_brain.eval()
            with torch.no_grad():
                val_emb = model_brain(tensor_X_val)
                ref_embs = []
                for s_i in range(0, len(tensor_X_tr), 2000):
                    e_i = min(s_i + 2000, len(tensor_X_tr))
                    ref_embs.append(model_brain(tensor_X_tr[s_i:e_i].to(DEVICE)))
                ref_emb = torch.cat(ref_embs, dim=0)
                cos_sim = torch.matmul(val_emb[:1000], ref_emb.t())
                preds_val = tensor_Y_tr[torch.argmax(cos_sim, dim=1).cpu()].numpy()
                true_val = Y_train_3cls[-len(val_emb):][:1000]
                acc_val = (preds_val == true_val).sum() / len(true_val) * 100
                print(f"   Epoch {epoch}/{EPOCHS} | Loss: {loss_val/len(train_loader):.4f} | Quick Val Acc: {acc_val:.2f}%", flush=True)
                if acc_val > best_brain_acc:
                    best_brain_acc = acc_val
                    torch.save(model_brain.state_dict(), 'best_brain_model.pth')

    # ── 2. TRAIN EXPERT 2: THE EYE (TCN / CNN) ────────────────────────
    print("\n🔥 Training Expert 2: The Eye (TCN / CNN)...", flush=True)
    model_eye = EyeSpecialistNet(input_dim=64).to(DEVICE)
    opt_eye = optim.AdamW(model_eye.parameters(), lr=LEARNING_RATE, weight_decay=1e-2)
    sch_eye = optim.lr_scheduler.CosineAnnealingLR(opt_eye, T_max=EPOCHS)
    
    best_eye_acc = 0.0
    for epoch in range(1, EPOCHS + 1):
        model_eye.train()
        loss_val = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            opt_eye.zero_grad()
            _, logits = model_eye(bx, return_logits=True)
            loss = criterion(logits, by)
            loss.backward()
            opt_eye.step()
            loss_val += loss.item()
        sch_eye.step()
        
        if epoch % 5 == 0 or epoch == EPOCHS:
            model_eye.eval()
            with torch.no_grad():
                val_emb = model_eye(tensor_X_val)
                ref_embs = []
                for s_i in range(0, len(tensor_X_tr), 2000):
                    e_i = min(s_i + 2000, len(tensor_X_tr))
                    ref_embs.append(model_eye(tensor_X_tr[s_i:e_i].to(DEVICE)))
                ref_emb = torch.cat(ref_embs, dim=0)
                cos_sim = torch.matmul(val_emb[:1000], ref_emb.t())
                preds_val = tensor_Y_tr[torch.argmax(cos_sim, dim=1).cpu()].numpy()
                true_val = Y_train_3cls[-len(val_emb):][:1000]
                acc_val = (preds_val == true_val).sum() / len(true_val) * 100
                print(f"   Epoch {epoch}/{EPOCHS} | Loss: {loss_val/len(train_loader):.4f} | Quick Val Acc: {acc_val:.2f}%", flush=True)
                if acc_val > best_eye_acc:
                    best_eye_acc = acc_val
                    torch.save(model_eye.state_dict(), 'best_eye_model.pth')

    if os.path.exists('best_brain_model.pth'): model_brain.load_state_dict(torch.load('best_brain_model.pth'))
    if os.path.exists('best_eye_model.pth'): model_eye.load_state_dict(torch.load('best_eye_model.pth'))
    model_brain.eval(); model_eye.eval()

    # ── 3. EMBEDDING CONCATENATION (Brain + Eye) ──────────────────────
    print("\n🔥 Extracting Joint Embeddings for the Panel Classifier...", flush=True)
    with torch.no_grad():
        brain_tr_list = []
        for s_i in range(0, len(tensor_X_tr), 2000):
            e_i = min(s_i + 2000, len(tensor_X_tr))
            brain_tr_list.append(model_brain(tensor_X_tr[s_i:e_i].to(DEVICE)).cpu().numpy())
        brain_tr = np.concatenate(brain_tr_list, axis=0)
        brain_val = model_brain(tensor_X_val).cpu().numpy()
        
        eye_tr_list = []
        for s_i in range(0, len(tensor_X_tr), 2000):
            e_i = min(s_i + 2000, len(tensor_X_tr))
            eye_tr_list.append(model_eye(tensor_X_tr[s_i:e_i].to(DEVICE)).cpu().numpy())
        eye_tr = np.concatenate(eye_tr_list, axis=0)
        eye_val = model_eye(tensor_X_val).cpu().numpy()

    X_tr_joint = np.concatenate([brain_tr, eye_tr], axis=1)
    X_val_joint = np.concatenate([brain_val, eye_val], axis=1)
    print(f"   ✅ Joint Train Shape: {X_tr_joint.shape} | Joint Val Shape: {X_val_joint.shape}", flush=True)

    # ── 4. TRAIN EXPERT 3: THE IMMUNE SHIELD (Isolation Forest) ────────
    print("\n🛡️ Training Expert 3: The Immune Shield (Isolation Forest)...", flush=True)
    set_seed(SEED)
    subset_indices = np.random.choice(len(X_tr_joint), size=min(30000, len(X_tr_joint)), replace=False)
    shield = IsolationForest(n_estimators=100, max_samples='auto', contamination=0.03, random_state=SEED, n_jobs=-1)
    shield.fit(X_tr_joint[subset_indices])
    
    val_anomaly_flags = shield.predict(X_val_joint)
    normal_pct = (val_anomaly_flags == 1).sum() / len(val_anomaly_flags) * 100
    print(f"   🛡️ News Shield initialized. Outlier Filter Rate: {100 - normal_pct:.2f}% (Skipping volatile periods)", flush=True)

    # ── 5. TRAIN EXPERT 4: THE HEART (XGBoost Panel Classifier) ────────
    print("\n🔥 Training Expert 4: The Heart (XGBoost Panel Classifier)...", flush=True)
    n_xgb_val   = max(2000, int(len(X_tr_joint) * 0.10))
    xgb_val_emb = X_tr_joint[-n_xgb_val:]
    xgb_val_lbl = Y_train_cls[-n_xgb_val:]
    xgb_tr_emb  = X_tr_joint[:-n_xgb_val]
    xgb_tr_lbl  = Y_train_cls[:-n_xgb_val]

    model_xgb = xgb.XGBClassifier(
        n_estimators=2500, max_depth=5, learning_rate=0.01,
        objective='multi:softprob', num_class=11, tree_method='hist',
        device='cpu', subsample=0.8, colsample_bytree=0.8,
        min_child_weight=20, reg_lambda=3.0, reg_alpha=1.0,
        early_stopping_rounds=50, eval_metric='mlogloss',
        random_state=SEED, n_jobs=-1, verbosity=0
    )
    model_xgb.fit(xgb_tr_emb, xgb_tr_lbl, eval_set=[(xgb_val_emb, xgb_val_lbl)], verbose=200)
    
    model_xgb.save_model('best_xgb_panel_ensemble.json')
    
    # ── 6. EVALUATION ──────────────────────────────────────────────────
    print("\n🔥 Final Evaluation Suite: Mixture of Experts (Doctors Panel)...", flush=True)
    probs_val = model_xgb.predict_proba(X_val_joint)
    preds_val = np.argmax(probs_val, axis=1)
    
    prob_down_val = np.sum(probs_val[:, 0:5], axis=1)
    prob_up_val = np.sum(probs_val[:, 6:11], axis=1)
    dir_conf_val = np.zeros_like(prob_up_val)
    for idx in range(len(preds_val)):
        pred = preds_val[idx]
        if pred > 5:
            dir_conf_val[idx] = prob_up_val[idx]
        elif pred < 5:
            dir_conf_val[idx] = prob_down_val[idx]
        else:
            dir_conf_val[idx] = probs_val[idx, 5]

    report_lines = []
    report_lines.append("\n⚡ MULTI-MODEL PANEL RESULTS (ALL PREDICTIONS - INCLUDING FLAT):")
    report_lines.append(f"   {'Min Confidence':<15} | {'Signals Count':<14} | {'Direction Acc':<15} | {'Group Acc':<10}")
    report_lines.append(f"   {'─'*65}")
    for thresh in [0.0, 0.50, 0.60, 0.70, 0.80, 0.85]:
        mask = (dir_conf_val >= thresh)
        count = mask.sum()
        if count == 0: continue
        acc_dir = (np.sign(preds_val[mask]-5) == np.sign(Yg5_val_cls[mask]-5)).sum() / count * 100
        acc_grp = accuracy_score(Yg5_val_cls[mask], preds_val[mask]) * 100
        report_lines.append(f"   {thresh*100:5.1f}%          | {count:6d} / {len(preds_val)} | {acc_dir:12.2f}% | {acc_grp:9.2f}%")
    report_lines.append(f"   {'─'*65}\n")

    report_lines.append("🔥 ACTIVE TRADE SIGNALS ONLY (EXCLUDING FLAT PREDICTIONS):")
    report_lines.append(f"   {'Min Confidence':<15} | {'Active Trades':<14} | {'Direction Acc':<15} | {'Group Acc':<10}")
    report_lines.append(f"   {'─'*65}")
    for thresh in [0.0, 0.50, 0.60, 0.70, 0.80, 0.85]:
        mask = (dir_conf_val >= thresh) & (preds_val != 5)
        count = mask.sum()
        if count == 0: continue
        acc_dir = (np.sign(preds_val[mask]-5) == np.sign(Yg5_val_cls[mask]-5)).sum() / count * 100
        acc_grp = accuracy_score(Yg5_val_cls[mask], preds_val[mask]) * 100
        report_lines.append(f"   {thresh*100:5.1f}%          | {count:6d} / {len(preds_val)} | {acc_dir:12.2f}% | {acc_grp:9.2f}%")
    report_lines.append(f"   {'─'*65}\n")

    report_lines.append("🛡️ SAFE MODE: ALL PREDICTIONS (ISOLATION FOREST FILTER ACTIVE):")
    report_lines.append(f"   {'Min Confidence':<15} | {'Signals Count':<14} | {'Direction Acc':<15} | {'Group Acc':<10}")
    report_lines.append(f"   {'─'*65}")
    clean_mask = (val_anomaly_flags == 1)
    for thresh in [0.0, 0.50, 0.60, 0.70, 0.80, 0.85]:
        mask = (dir_conf_val >= thresh) & clean_mask
        count = mask.sum()
        if count == 0: continue
        acc_dir = (np.sign(preds_val[mask]-5) == np.sign(Yg5_val_cls[mask]-5)).sum() / count * 100
        acc_grp = accuracy_score(Yg5_val_cls[mask], preds_val[mask]) * 100
        report_lines.append(f"   {thresh*100:5.1f}%          | {count:6d} / {len(preds_val)} | {acc_dir:12.2f}% | {acc_grp:9.2f}%")
    report_lines.append(f"   {'─'*65}\n")

    report_lines.append("🛡️ SAFE MODE: ACTIVE TRADE SIGNALS ONLY (EXCLUDING FLAT PREDICTIONS):")
    report_lines.append(f"   {'Min Confidence':<15} | {'Active Trades':<14} | {'Direction Acc':<15} | {'Group Acc':<10}")
    report_lines.append(f"   {'─'*65}")
    for thresh in [0.0, 0.50, 0.60, 0.70, 0.80, 0.85]:
        mask = (dir_conf_val >= thresh) & (preds_val != 5) & clean_mask
        count = mask.sum()
        if count == 0: continue
        acc_dir = (np.sign(preds_val[mask]-5) == np.sign(Yg5_val_cls[mask]-5)).sum() / count * 100
        acc_grp = accuracy_score(Yg5_val_cls[mask], preds_val[mask]) * 100
        report_lines.append(f"   {thresh*100:5.1f}%          | {count:6d} / {len(preds_val)} | {acc_dir:12.2f}% | {acc_grp:9.2f}%")
    report_lines.append(f"   {'─'*65}\n")

    # ── SESSION-WISE MARKET DYNAMICS REPORT ──
    try:
        dt_index = pd.to_datetime(T_val)
        hours_gmt = dt_index.hour
        
        # Define session masks (assuming raw timestamps are in GMT/UTC)
        london_mask = (hours_gmt >= 8) & (hours_gmt < 16)
        ny_mask = (hours_gmt >= 13) & (hours_gmt < 21)
        # Asian is Tokyo + Sydney (approx 21:00 to 08:00 GMT next day)
        asian_mask = (hours_gmt >= 21) | (hours_gmt < 8)
        
        report_lines.append("🌍 GLOBAL FOREX SESSION PERFORMANCE (ACTIVE TRADES >=70% CONFIDENCE - SAFE MODE):")
        report_lines.append(f"   {'Session Name':<20} | {'Active Trades':<14} | {'Direction Acc':<15} | {'Avg Confidence':<14}")
        report_lines.append(f"   {'─'*71}")
        
        sessions = [
            ("London (08-16 GMT)", london_mask),
            ("New York (13-21 GMT)", ny_mask),
            ("Asian (21-08 GMT)", asian_mask)
        ]
        
        for name, sess_mask in sessions:
            mask = (dir_conf_val >= 0.70) & (preds_val != 5) & clean_mask & sess_mask
            count = mask.sum()
            if count == 0:
                report_lines.append(f"   {name:<20} | {count:6d} / {sess_mask.sum():5d} | {'N/A':>15} | {'N/A':>14}")
                continue
            acc_dir = (np.sign(preds_val[mask]-5) == np.sign(Yg5_val_cls[mask]-5)).sum() / count * 100
            avg_conf = np.mean(dir_conf_val[mask]) * 100
            report_lines.append(f"   {name:<20} | {count:6d} / {sess_mask.sum():5d} | {acc_dir:13.2f}% | {avg_conf:12.1f}%")
        report_lines.append(f"   {'─'*71}\n")
    except Exception as e:
        report_lines.append(f"⚠️ Could not generate Session-wise Performance Report: {e}\n")

    # ── FINAL PROOF TABLE ──
    # 1. Print last 15 consecutive samples to the screen/report summary
    report_lines.append("\n   🔍 PROOF TABLE — Last 15 Consecutive Candles in Validation Data (Unseen Data):")
    report_lines.append(f"   {'Time':<22} | {'Real Pips':>10} | {'Real Group':<22} | {'AI Group [Conf %]':<28} | R")
    report_lines.append(f"   {'─'*112}")
    start_idx_val = max(0, len(preds_val) - 15)
    for idx in range(start_idx_val, len(preds_val)):
        ok = '✅' if np.sign(preds_val[idx]-5)==np.sign(Yg5_val_cls[idx]-5) else '❌'
        ai_label_conf = f"{class_to_label(preds_val[idx])} [{dir_conf_val[idx]*100:.1f}%]"
        report_lines.append(f"   {str(T_val[idx])[:19]:<22} | {Yr5_val_cont[idx]:>+10.2f}p | {class_to_label(Yg5_val_cls[idx]):<22} | {ai_label_conf:<28} | {ok}")
    report_lines.append(f"   {'─'*112}\n")

    report_content = "\n".join(report_lines)
    print(report_content, flush=True)

    # Save summary report
    with open('ensemble_panel_report.txt', 'w', encoding='utf-8') as f:
        f.write(report_content)
    print("📝 Saved summary report to ensemble_panel_report.txt", flush=True)

    # 2. Save ALL validation candles to validation_proof_table_all.txt
    txt_out = 'validation_proof_table_all.txt'
    with open(txt_out, 'w', encoding='utf-8') as f:
        f.write(f"🔍 PROOF TABLE — All {len(preds_val):,} Consecutive Candles in Validation Data (Unseen Data):\n")
        f.write(f"{'Time':<22} | {'Real Pips':>10} | {'Real Group':<22} | {'AI Group [Conf %]':<28} | R\n")
        f.write("─"*112 + "\n")
        for idx in range(len(preds_val)):
            ok = '✅' if np.sign(preds_val[idx]-5)==np.sign(Yg5_val_cls[idx]-5) else '❌'
            ai_label_conf = f"{class_to_label(preds_val[idx])} [{dir_conf_val[idx]*100:.1f}%]"
            f.write(f"{str(T_val[idx])[:19]:<22} | {Yr5_val_cont[idx]:>+10.2f}p | {class_to_label(Yg5_val_cls[idx]):<22} | {ai_label_conf:<28} | {ok}\n")
    print(f"📊 Saved complete proof table of all {len(preds_val):,} candles to {txt_out}", flush=True)

if __name__ == '__main__':
    run_specialist_ensemble()
