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
EMBEDDING_DIM        = 64     
EPOCHS               = 40     
LEARNING_RATE        = 0.001
TRIPLET_MARGIN       = 0.5
DEVICE               = 'cuda' if torch.cuda.is_available() else 'cpu'
SEED                 = 42     

# ── PIP GROUP FUNCTIONS ───────────────────────────────────────────
def pips_to_class(pips):
    if isinstance(pips, np.ndarray):
        classes = np.zeros_like(pips, dtype=np.int64)
        classes[np.abs(pips) < 1.0] = 15
        pump_mask = (pips >= 1.0)
        classes[pump_mask] = 15 + np.clip(pips[pump_mask].astype(np.int64), 1, 15)
        dump_mask = (pips <= -1.0)
        classes[dump_mask] = 15 - np.clip(np.abs(pips[dump_mask]).astype(np.int64), 1, 15)
        return classes
    else:
        if abs(pips) < 1.0: return 15
        elif pips >= 1.0:   return min(15 + int(pips), 30)
        else:               return max(15 - int(abs(pips)), 0)

def class_to_label(c):
    if c == 15:    return "Flat (<1p)"
    elif c > 15:   return "PUMP (15p+)" if (c-15)==15 else f"PUMP ({c-15}-{c-14}p)"
    else:          return "DUMP (15p+)" if (15-c)==15 else f"DUMP ({15-c}-{16-c}p)"

# ── FEATURE EXTRACTION ──────────────────────────────────────────────
def extract_and_cache(path, cache_dir, custom_base=None):
    os.makedirs(cache_dir, exist_ok=True)
    base      = custom_base if custom_base else os.path.splitext(os.path.basename(path))[0]
    X_path    = os.path.join(cache_dir, f"X_{base}_3m.npy")
    meta_path = os.path.join(cache_dir, f"meta_{base}_3m.npz")
    temp_feat_path = os.path.join(cache_dir, f"temp_feat_{base}_3m.npy")

    if os.path.exists(X_path) and os.path.exists(meta_path):
        print(f"   ✅ Cache found: {base} (3m) — skipping extraction.", flush=True)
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
    feat_np = np.lib.format.open_memmap(temp_feat_path, mode='w+', dtype=np.float32, shape=(N_rows, 57), fortran_order=True)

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
    feat_np[:, 5] = feat_2.copy().astype(np.float32)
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
    feat_np[:, 23] = v1_sum.rolling(15, min_periods=1).mean().astype(np.float32)
    feat_np[:, 24] = df_1s['ofi_sum'].rolling(20, min_periods=1).mean().fillna(0).astype(np.float32)
    feat_np[:, 25] = df_1s['ofi_sum'].rolling(20, min_periods=1).var().fillna(0).astype(np.float32)
    
    bv = pd.Series(np.where(v1_sum > 0, total_vol, np.where(v1_sum < 0, 0, total_vol / 2)), index=df_1s.index)
    sv = total_vol - bv
    feat_np[:, 26] = (((bv.rolling(50, min_periods=1).sum() - sv.rolling(50, min_periods=1).sum()).abs()) / (total_vol.rolling(50, min_periods=1).sum() + 1e-5)).astype(np.float32)
    feat_np[:, 27] = (v1_sum.abs() / (total_vol + 1e-5)).astype(np.float32)
    feat_np[:, 28] = df_1s['ofi_sum'].astype(np.float32)
    feat_np[:, 29] = (df_1s['ask_vol_sum'] / (df_1s['bid_vol_sum'] + 1e-5)).astype(np.float32)
    feat_np[:, 30] = df_1s['dt_var'].rolling(5, min_periods=1).mean().fillna(0).astype(np.float32)
    feat_np[:, 31] = df_1s['dt_var'].rolling(15, min_periods=1).mean().fillna(0).astype(np.float32)
    
    def hurst(s, N):
        rs = (s.rolling(N, min_periods=2).max() - s.rolling(N, min_periods=2).min()) / (s.rolling(N, min_periods=2).std().fillna(1e-5) + 1e-5)
        return np.log(rs + 1e-5) / np.log(N)
    
    feat_np[:, 32] = hurst(df_1s['mid_last'], 100).fillna(0.5).astype(np.float32)
    feat_np[:, 33] = v1_sum.rolling(50, min_periods=1).var().fillna(0).astype(np.float32)
    feat_np[:, 34] = (vol_20 / (vol_20.rolling(100, min_periods=1).mean() + 1e-5)).astype(np.float32)
    feat_np[:, 35] = hurst(df_1s['mid_last'], 50).fillna(0.5).astype(np.float32)
    feat_np[:, 36] = v1_sum.rolling(20, min_periods=1).var().fillna(0).astype(np.float32)
    
    sd = (np.sign(v1_sum) == np.sign(v1_sum.shift(1))).astype(np.float32)
    feat_np[:, 37] = sd.rolling(20, min_periods=1).mean().fillna(0).astype(np.float32)
    feat_np[:, 38] = sd.rolling(50, min_periods=1).mean().fillna(0).astype(np.float32)
    feat_np[:, 39] = sd.rolling(100, min_periods=1).mean().fillna(0).astype(np.float32)
    
    t_arr = np.arange(N_rows)
    for i, period in enumerate([5, 10, 20, 40, 80, 160, 320, 640]):
        feat_np[:, 40 + i] = np.sin(t_arr * (2 * np.pi / period)).astype(np.float32)
    feat_np[:, 48] = (df_1s['spread_mean'] / (df_1s['spread_mean'].rolling(100, min_periods=1).mean() + 1e-5)).astype(np.float32)
    feat_np[:, 49] = v1_sum.rolling(500, min_periods=1).std().fillna(0).astype(np.float32)
    feat_np[:, 50] = (v1_sum ** 2).rolling(50, min_periods=1).sum().fillna(0).astype(np.float32)

    feat_np.flush()
    del v1_sum, total_vol, vol_20, mean_100, std_100, high_100, low_100
    del feat_0, feat_1, feat_2, feat_7, feat_14, bv, sv, sd, t_arr
    gc.collect()

    mask_5m = (df_1s.index.minute % 5 == 4) & (df_1s.index.second == 55)
    snaps   = np.where(mask_5m)[0]
    arr_mid   = df_1s['mid_last'].values
    arr_times = df_1s.index.astype(str).values

    valid_snaps, Yr3_sub, T_sub, P_sub = [], [], [], []
    for idx in snaps:
        if idx < SEQ_LEN or idx+185 >= len(df_1s): continue
        next_open = arr_mid[idx+5]; close_3m = arr_mid[idx+185] # 3-minute target
        valid_snaps.append(idx)
        Yr3_sub.append((close_3m - next_open)*100000)
        T_sub.append(arr_times[idx])
        P_sub.append([next_open, close_3m])

    if len(valid_snaps) == 0:
        print(f"   ❌ No valid snapshots in {os.path.basename(path)}", flush=True)
        del df_1s, feat_np; gc.collect()
        try: os.remove(temp_feat_path)
        except: pass
        return None, None

    N = len(valid_snaps)
    X_windows = np.lib.format.open_memmap(X_path, mode='w+', dtype=np.float16, shape=(N, SEQ_LEN, 57))
    
    batch_size = 2000
    for start_i in range(0, N, batch_size):
        end_i = min(start_i + batch_size, N)
        temp_batch = np.empty((end_i - start_i, SEQ_LEN, 57), dtype=np.float16)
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
             Yr5 = np.array(Yr3_sub, dtype=np.float32), 
             T   = np.array(T_sub),
             P   = np.array(P_sub, dtype=np.float32))

    size_gb = (N * SEQ_LEN * 57 * 2) / 1e9
    print(f"      ✅ Cached {N:,} windows (3m) | Size: {size_gb:.2f} GB | {time.time()-t0:.1f}s", flush=True)
    del df_1s; gc.collect()
    return X_path, meta_path

# ── PYTORCH METRIC NETWORK ────────────────────────────────────────
class MetricLearningNet(nn.Module):
    def __init__(self, input_dim=570, embedding_dim=EMBEDDING_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.GELU(),
            nn.Dropout(0.3),
            
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Dropout(0.3),
            
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Dropout(0.2),
            
            nn.Linear(256, embedding_dim)
        )
        
    def forward(self, x):
        emb = self.net(x)
        return nn.functional.normalize(emb, p=2, dim=1)

# ── CUSTOM BATCH TRIPLET LOSS ─────────────────────────────────────
class BatchTripletLoss(nn.Module):
    def __init__(self, margin=TRIPLET_MARGIN):
        super().__init__()
        self.margin = margin
        
    def forward(self, embeddings, labels):
        dot_product = torch.matmul(embeddings, embeddings.t())
        dists = torch.clamp(2.0 - 2.0 * dot_product, min=0.0)
        dists = torch.sqrt(dists + 1e-8)
        
        pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)).float()
        pos_mask.fill_diagonal_(0.0)
        
        neg_mask = (labels.unsqueeze(0) != labels.unsqueeze(1)).float()
        
        pos_counts = pos_mask.sum(dim=1)
        d_ap_mean = (dists * pos_mask).sum(dim=1) / (pos_counts + 1e-8)
        
        neg_counts = neg_mask.sum(dim=1)
        d_an_mean = (dists * neg_mask).sum(dim=1) / (neg_counts + 1e-8)
        
        diff = d_ap_mean - d_an_mean + self.margin
        loss = torch.clamp(diff, min=0.0)
        
        valid_anchors = (pos_counts > 0) & (neg_counts > 0)
        if valid_anchors.sum() > 0:
            return loss[valid_anchors].mean()
        else:
            return torch.tensor(0.0, device=embeddings.device, requires_grad=True)

# ── PIPELINE RUNNER ───────────────────────────────────────────────
def run_hybrid_pipeline():
    global SEED, CACHE_DIR
    import argparse
    parser = argparse.ArgumentParser(description="🔱 Institutional Hybrid Deep Metric + XGBoost Predictor (3m Horizon)")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed for reproducibility")
    args, unknown = parser.parse_known_args()
    SEED = args.seed

    set_seed(SEED)
    print(f"🔱 INSTITUTIONAL HYBRID DEEP METRIC + XGBOOST PREDICTOR (Seed: {SEED} - 3-Minute Horizon)", flush=True)
    print(f"   Device: {DEVICE.upper()}\n", flush=True)
    
    required_bases = ['EURUSD_V3_PART_1', 'EURUSD_V3_PART_2', 'EURUSD_V3_PART_3', 'EURUSD_V3_PART_4', 'EURUSD_V3_PART_5']
    
    # 1. Try to see if cache files are already fully present in the current CACHE_DIR
    cache_found = True
    for base in required_bases:
        X_path = os.path.join(CACHE_DIR, f"X_{base}_3m.npy")
        meta_path = os.path.join(CACHE_DIR, f"meta_{base}_3m.npz")
        if not os.path.exists(X_path) or not os.path.exists(meta_path):
            cache_found = False
            break
            
    # 2. If not found in CACHE_DIR, scan /kaggle/input and '.' recursively to see if they exist in some dataset folder
    if not cache_found:
        print(f"ℹ️ Cache files (3m) not fully found in default '{CACHE_DIR}'. Scanning '/kaggle/input' and '.' to locate pre-existing caches...", flush=True)
        possible_dirs = []
        search_roots = ['/kaggle/input', '.']
        for r_dir in search_roots:
            if os.path.exists(r_dir):
                for root, dirs, files in os.walk(r_dir):
                    has_all = True
                    for base in required_bases:
                        if f"X_{base}_3m.npy" not in files or f"meta_{base}_3m.npz" not in files:
                            has_all = False
                            break
                    if has_all:
                        possible_dirs.append(root)
                        break
        
        if possible_dirs:
            CACHE_DIR = possible_dirs[0]
            print(f"✅ Found complete cache files (3m) in directory: '{CACHE_DIR}'! Using it directly.", flush=True)
            cache_found = True
        else:
            print("ℹ️ Pre-existing cache files (3m) not found. Checking for source CSVs to extract features...", flush=True)
            
    # 3. If cache files are not found, search for source CSVs and extract features
    if not cache_found:
        missing_bases = []
        for base in required_bases:
            X_path = os.path.join(CACHE_DIR, f"X_{base}_3m.npy")
            meta_path = os.path.join(CACHE_DIR, f"meta_{base}_3m.npz")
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
    cache_files = sorted(glob.glob(os.path.join(CACHE_DIR, "X_EURUSD_V3_PART_*_3m.npy")))
    
    if not cache_files:
        print(f"❌ No cache files (X_EURUSD_V3_PART_*_3m.npy) found in '{CACHE_DIR}'!", flush=True)
        return
        
    bases = [os.path.basename(f)[2:-7] for f in cache_files]
    print(f"ℹ️ Found cache parts (3m): {bases}", flush=True)
    
    if len(bases) == 1:
        base = bases[0]
        X_path = os.path.join(CACHE_DIR, f"X_{base}_3m.npy")
        meta_path = os.path.join(CACHE_DIR, f"meta_{base}_3m.npz")
        
        print(f"⏳ Loading and splitting single part {base} (3m)...", flush=True)
        meta = np.load(meta_path, allow_pickle=True)
        targets_cont = meta['Yr5']
        targets_cls = pips_to_class(targets_cont)
        times = meta['T']
        
        X_mmap = np.load(X_path, mmap_mode='r')
        N = X_mmap.shape[0]
        
        X_ds = np.empty((N, 570), dtype=np.float32)
        chunk_size = 5000
        for i in range(0, N, chunk_size):
            end_i = min(i + chunk_size, N)
            window_slice = np.array(X_mmap[i:end_i], dtype=np.float32)
            window_slice = window_slice[:, :290, :]
            reshaped = window_slice.reshape(-1, 10, 29, 57)
            X_ds[i:end_i] = reshaped.mean(axis=2).reshape(-1, 570)
            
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
        train_bases = bases[:-1]
        val_base = bases[-1]
        print(f"ℹ️ Using {train_bases} for training, and {val_base} for validation.", flush=True)
        
        print("⏳ Loading & Downsampling Training data (3m)...", flush=True)
        X_train_list, Y_train_list, Y_train_cont_list = [], [], []
        
        chunk_size = 5000
        for base in train_bases:
            X_path = os.path.join(CACHE_DIR, f"X_{base}_3m.npy")
            meta_path = os.path.join(CACHE_DIR, f"meta_{base}_3m.npz")
            
            meta = np.load(meta_path, allow_pickle=True)
            targets_cont = meta['Yr5']
            targets_cls = pips_to_class(targets_cont)
            
            X_mmap = np.load(X_path, mmap_mode='r')
            N = X_mmap.shape[0]
            
            X_ds = np.empty((N, 570), dtype=np.float32)
            for i in range(0, N, chunk_size):
                end_i = min(i + chunk_size, N)
                window_slice = np.array(X_mmap[i:end_i], dtype=np.float32)
                window_slice = window_slice[:, :290, :]
                reshaped = window_slice.reshape(-1, 10, 29, 57)
                X_ds[i:end_i] = reshaped.mean(axis=2).reshape(-1, 570)
                
            X_train_list.append(X_ds)
            Y_train_list.append(targets_cls)
            Y_train_cont_list.append(targets_cont)
            gc.collect()
            
        X_train      = np.concatenate(X_train_list, axis=0)
        Y_train_cls  = np.concatenate(Y_train_list, axis=0)
        Y_train_cont = np.concatenate(Y_train_cont_list, axis=0)
        print(f"✅ Loaded {X_train.shape[0]:,} training windows (3m).", flush=True)
        
        print(f"⏳ Loading Validation data (3m): {val_base}...", flush=True)
        val_X_path = os.path.join(CACHE_DIR, f"X_{val_base}_3m.npy")
        val_meta_path = os.path.join(CACHE_DIR, f"meta_{val_base}_3m.npz")
        
        meta_val     = np.load(val_meta_path, allow_pickle=True)
        Yr5_val_cont = meta_val['Yr5']
        Yg5_val_cls  = pips_to_class(Yr5_val_cont)
        T_val        = meta_val['T']
        
        X_val_mmap = np.load(val_X_path, mmap_mode='r')
        N_val = X_val_mmap.shape[0]
        
        X_val_ds = np.empty((N_val, 570), dtype=np.float32)
        for i in range(0, N_val, chunk_size):
            end_i = min(i + chunk_size, N_val)
            window_slice = np.array(X_val_mmap[i:end_i], dtype=np.float32)
            window_slice = window_slice[:, :290, :]
            reshaped = window_slice.reshape(-1, 10, 29, 57)
            X_val_ds[i:end_i] = reshaped.mean(axis=2).reshape(-1, 570)
            
        print(f"✅ Loaded {N_val:,} validation windows (3m).", flush=True)

    # Scale features
    print("⏳ Scaling features (3m)...", flush=True)
    X_mean = X_train.mean(axis=0, keepdims=True)
    X_std  = X_train.std(axis=0, keepdims=True) + 1e-5
    X_train_scaled = (X_train - X_mean) / X_std
    X_val_scaled = (X_val_ds - X_mean) / X_std
    
    print(f"✅ Scaled train shape: {X_train_scaled.shape}, val shape: {X_val_scaled.shape}", flush=True)
    
    tensor_X_tr = torch.tensor(X_train_scaled, dtype=torch.float32)
    tensor_Y_tr = torch.tensor(Y_train_cls, dtype=torch.long)
    tensor_X_val = torch.tensor(X_val_scaled, dtype=torch.float32).to(DEVICE)
    
    train_dataset = torch.utils.data.TensorDataset(tensor_X_tr, tensor_Y_tr)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    
    model = MetricLearningNet().to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = BatchTripletLoss()
    
    print("\n🔥 Phase 1: Training Representation Embeddings (PyTorch Metric Learning - 3m)...", flush=True)
    
    best_val_acc = 0.0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        epoch_loss = 0.0
        t0 = time.time()
        
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
            
            optimizer.zero_grad()
            embeddings = model(batch_x)
            loss = criterion(embeddings, batch_y)
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
        scheduler.step()
        avg_loss = epoch_loss / len(train_loader)
        
        if epoch == 1 or epoch % 5 == 0 or epoch == EPOCHS:
            model.eval()
            with torch.no_grad():
                ref_embs = []
                emb_batch_size = 20000
                for start_idx in range(0, len(tensor_X_tr), emb_batch_size):
                    end_idx = min(start_idx + emb_batch_size, len(tensor_X_tr))
                    batch_ref = tensor_X_tr[start_idx:end_idx].to(DEVICE)
                    ref_embs.append(model(batch_ref))
                ref_emb = torch.cat(ref_embs, dim=0)
                ref_labels = tensor_Y_tr.to(DEVICE)
                
                val_emb = model(tensor_X_val)
                
                val_preds_list = []
                chunk_size_val = 1000
                for start_idx in range(0, len(val_emb), chunk_size_val):
                    end_idx = min(start_idx + chunk_size_val, len(val_emb))
                    val_chunk = val_emb[start_idx:end_idx]
                    cos_sim = torch.matmul(val_chunk, ref_emb.t())
                    nn_indices = torch.argmax(cos_sim, dim=1)
                    val_preds_list.append(ref_labels[nn_indices])
                preds_val = torch.cat(val_preds_list, dim=0).cpu().numpy()
                
                acc_dir_val = (np.sign(preds_val-15) == np.sign(Yg5_val_cls-15)).sum() / len(Yg5_val_cls) * 100
                print(f"🔄 Epoch {epoch}/{EPOCHS} Done | Loss: {avg_loss:.4f} | Val Dir Acc (1-NN): {acc_dir_val:.2f}% | Time: {time.time()-t0:.1f}s", flush=True)
                
                if acc_dir_val > best_val_acc:
                    best_val_acc = acc_dir_val
                    torch.save(model.state_dict(), 'best_metric_model_3m.pth')
        else:
            print(f"🔄 Epoch {epoch}/{EPOCHS} Done | Loss: {avg_loss:.4f} | Time: {time.time()-t0:.1f}s", flush=True)
            
    print(f"\n🏆 PyTorch Metric Learning Complete! Best 1-NN Val Acc: {best_val_acc:.2f}%", flush=True)
    
    # ── PHASE 2: EXTRACT EMBEDDINGS ──────────────────────────────────────
    print("\n🔥 Phase 2: Extracting Clean 64-Dimensional Embeddings (3m)...", flush=True)
    if os.path.exists('best_metric_model_3m.pth'):
        model.load_state_dict(torch.load('best_metric_model_3m.pth'))
    model.eval()
    
    with torch.no_grad():
        train_embs_list = []
        for start_idx in range(0, len(tensor_X_tr), 20000):
            end_idx = min(start_idx + 20000, len(tensor_X_tr))
            batch_x = tensor_X_tr[start_idx:end_idx].to(DEVICE)
            train_embs_list.append(model(batch_x).cpu().numpy())
        train_embeddings = np.concatenate(train_embs_list, axis=0)
        val_embeddings = model(tensor_X_val).cpu().numpy()
        
    print(f"   ✅ Extracted Train Embeddings (3m): {train_embeddings.shape}", flush=True)
    print(f"   ✅ Extracted Val Embeddings (3m): {val_embeddings.shape}", flush=True)
    
    # ── PHASE 3: TRAIN XGBOOST ON EMBEDDINGS ────────────────────────────────
    print("\n🔥 Phase 3: Fitting XGBoost Classifier (3m Horizon)...", flush=True)
    t_xgb0 = time.time()
    
    xgb_device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    model_xgb = xgb.XGBClassifier(
        n_estimators=200,          
        max_depth=6,               
        learning_rate=0.05,
        objective='multi:softprob',
        num_class=31,
        tree_method='hist',
        device=xgb_device,
        random_state=SEED,
        n_jobs=-1
    )
    
    model_xgb.fit(train_embeddings, Y_train_cls)
    print(f"   ✅ XGBoost Training Completed in {time.time()-t_xgb0:.1f}s!", flush=True)
    
    model_xgb.save_model('best_xgb_classifier_3m.json')
    
    # ── EVALUATION ──────────────────────────────────────────────────────────
    print("\n🔥 Phase 4: Final Evaluation Suite (3m Horizon)...", flush=True)
    
    probs_val = model_xgb.predict_proba(val_embeddings)
    max_probs_val = np.max(probs_val, axis=1)
    preds_val = np.argmax(probs_val, axis=1)
    
    ref_limit_tr = min(10000, len(train_embeddings))
    probs_tr = model_xgb.predict_proba(train_embeddings[-ref_limit_tr:])
    preds_tr = np.argmax(probs_tr, axis=1)
    y_tr_eval = Y_train_cls[-ref_limit_tr:]
    
    acc_grp_val = accuracy_score(Yg5_val_cls, preds_val) * 100
    acc_dir_val = (np.sign(preds_val-15) == np.sign(Yg5_val_cls-15)).sum() / len(Yg5_val_cls) * 100
    non_flat_val = (preds_val != 15)
    acc_dir_nf_val = (np.sign(preds_val[non_flat_val]-15) == np.sign(Yg5_val_cls[non_flat_val]-15)).sum() / non_flat_val.sum() * 100 if non_flat_val.sum() > 0 else 0.0
    
    acc_grp_tr = accuracy_score(y_tr_eval, preds_tr) * 100
    acc_dir_tr = (np.sign(preds_tr-15) == np.sign(y_tr_eval-15)).sum() / len(y_tr_eval) * 100
    
    print(f"📊 HYBRID 3-MINUTE MODEL RESULTS:")
    print(f"   Same Data (Training) XGBoost -> Group Acc: {acc_grp_tr:.2f}% | Dir Acc: {acc_dir_tr:.2f}%", flush=True)
    print(f"   Unseen Data (Validation) XGBoost -> Group Acc: {acc_grp_val:.2f}% | Dir Acc: {acc_dir_val:.2f}% | Non-Flat Dir Acc: {acc_dir_nf_val:.2f}%", flush=True)
    print(f"   Active Signals predicted: {non_flat_val.sum():,} out of {len(preds_val):,}", flush=True)
    print("   ──────────────────────────────────────────────────────────────────────────", flush=True)
    
    print("\n⚡ CONFIDENCE THRESHOLD ANALYSIS (3-MINUTE UNSEEN VALIDATION DATA):", flush=True)
    print(f"   {'Min Prob Threshold':<20} | {'Signals Filtered':<18} | {'Direction Acc':<15} | {'Group Acc':<12}", flush=True)
    print(f"   {'─'*75}", flush=True)
    for thresh in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]:
        mask = (max_probs_val >= thresh)
        count = mask.sum()
        if count == 0: continue
        
        acc_dir = (np.sign(preds_val[mask]-15) == np.sign(Yg5_val_cls[mask]-15)).sum() / count * 100
        acc_grp = accuracy_score(Yg5_val_cls[mask], preds_val[mask]) * 100
        print(f"   {thresh*100:5.1f}% confidence   | {count:6d} / {len(preds_val):5d} ({count/len(preds_val)*100:5.1f}%) | {acc_dir:12.2f}% | {acc_grp:9.2f}%", flush=True)
    print(f"   {'─'*75}\n", flush=True)

    extreme_mask = (preds_val == 0) | (preds_val == 30)
    extreme_count = extreme_mask.sum()
    if extreme_count > 0:
        extreme_acc_dir = (np.sign(preds_val[extreme_mask]-15) == np.sign(Yg5_val_cls[extreme_mask]-15)).sum() / extreme_count * 100
        print(f"🔥 EXTREME PREDICTIONS ONLY (PUMP 15p+ / DUMP 15p+):", flush=True)
        print(f"   Total Extreme Predictions: {extreme_count} | Dir Acc: {extreme_acc_dir:.2f}%", flush=True)
        print("   ──────────────────────────────────────────────────────────────────────────\n", flush=True)

    print(f"\n   🔍 PROOF TABLE — Last 200 Consecutive Candles in Validation Data (Unseen Data - 3m Horizon):")
    print(f"   {'Time':<22} | {'Real Pips':>10} | {'Real Group':<22} | {'AI Group [Conf %]':<28} | R")
    print(f"   {'─'*112}")
    start_idx_val = max(0, len(preds_val) - 200)
    for idx in range(start_idx_val, len(preds_val)):
        ok = '✅' if np.sign(preds_val[idx]-15)==np.sign(Yg5_val_cls[idx]-15) else '❌'
        ai_label_conf = f"{class_to_label(preds_val[idx])} [{max_probs_val[idx]*100:.1f}%]"
        print(f"   {str(T_val[idx])[:19]:<22} | {Yr5_val_cont[idx]:>+10.2f}p | {class_to_label(Yg5_val_cls[idx]):<22} | {ai_label_conf:<28} | {ok}", flush=True)
    print(f"   {'─'*112}\n")

if __name__ == '__main__':
    run_hybrid_pipeline()
