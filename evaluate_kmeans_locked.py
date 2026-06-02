import numpy as np
import os, time, gc
import torch
import pandas as pd
from sklearn.cluster import MiniBatchKMeans

# ── CONFIG ───────────────────────────────────────────────────────
CACHE_DIR            = '/kaggle/working/feat_cache' if os.path.exists('/kaggle/working') else './feat_cache'
K_TOTAL              = 20000  # Target number of locked centroids
BATCH_SIZE           = 1024   # Query batch size for GPU distance calculations
K_NEIGHBORS          = 15     # Number of nearest neighbors to vote for real confidence
CONF_THRESHOLD       = 0.70   # Confidence filter threshold (e.g. 70% neighbor agreement)
FLAT_THRESHOLD       = 0.38
SEQ_LEN              = 295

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

def class_to_pip_val(c):
    if c == 15:    return 0.0
    elif c > 15:   return 15.5 if (c-15)==15 else float(c-15)+0.5
    else:          return -15.5 if (15-c)==15 else -(float(15-c)+0.5)

def vote_predictions(top_labels, K_neighbors):
    """
    top_labels: [B, K_neighbors] array of neighbor classes
    K_neighbors: int
    """
    preds = []
    confs = []
    
    for row in top_labels:
        # Map classes to directions: PUMP (>15), DUMP (<15), Flat (15)
        dirs = np.zeros(K_neighbors, dtype=np.int32)
        dirs[row > 15] = 1
        dirs[row < 15] = -1
        
        # Count direction votes
        pump_votes = np.sum(dirs == 1)
        dump_votes = np.sum(dirs == -1)
        flat_votes = np.sum(dirs == 0)
        
        votes = [dump_votes, flat_votes, pump_votes]
        win_dir_idx = np.argmax(votes) # 0: DUMP, 1: Flat, 2: PUMP
        win_dir = win_dir_idx - 1
        win_votes = votes[win_dir_idx]
        
        confidence = win_votes / K_neighbors
        confs.append(confidence)
        
        if win_dir == 0:
            preds.append(15) # Flat
        elif win_dir == 1:
            pump_classes = row[row > 15]
            if len(pump_classes) > 0:
                vals, counts = np.unique(pump_classes, return_counts=True)
                preds.append(vals[np.argmax(counts)])
            else:
                preds.append(16)
        else:
            dump_classes = row[row < 15]
            if len(dump_classes) > 0:
                vals, counts = np.unique(dump_classes, return_counts=True)
                preds.append(vals[np.argmax(counts)])
            else:
                preds.append(14)
                
    return np.array(preds), np.array(confs)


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

    # Reduced chunksize to prevent memory spikes in pandas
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
        
        # Calculate Spread and OFI
        chunk['mid'] = (chunk['ask'] + chunk['bid']) / 2
        chunk['spread'] = (chunk['ask'] - chunk['bid']) * 100000
        bid_p = chunk['bid'].shift(1); ask_p = chunk['ask'].shift(1)
        ofi  = np.where(chunk['bid']>bid_p, chunk['bid_vol'], np.where(chunk['bid']<bid_p, -chunk['bid_vol'], 0))
        ofi += np.where(chunk['ask']<ask_p, chunk['ask_vol'], np.where(chunk['ask']>ask_p, -chunk['ask_vol'], 0))
        chunk['ofi'] = ofi.astype(np.float32)
        del bid_p, ask_p, ofi
        
        chunk.set_index('dt', inplace=True); chunk.sort_index(inplace=True)
        chunk['dt_var'] = chunk.index.to_series().diff().dt.total_seconds().fillna(0).values
        
        # Single-pass resampling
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

    # ── 57 FEATURES ────────────────────────────────────────────────────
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

    # ── FIND SNAPSHOT INDICES ──────────────────────────────────────────────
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
             Yr5 = np.array(Yr5_sub, dtype=np.float32),
             T   = np.array(T_sub),
             P   = np.array(P_sub, dtype=np.float32))

    size_gb = (N * SEQ_LEN * 57 * 2) / 1e9
    print(f"      ✅ Cached {N:,} windows | Size: {size_gb:.2f} GB | {time.time()-t0:.1f}s", flush=True)
    
    del df_1s; gc.collect()
    return X_path, meta_path


# ── KMEANS FITTING & EVALUATION ───────────────────────────────────
def run_kmeans_evaluation():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        try:
            # Test simple tensor operation to verify CUDA compiler compatibility with this GPU
            tx = torch.randn(2, 5, device=device)
            ty = torch.randn(2, 5, device=device)
            _ = torch.cdist(tx, ty)
        except Exception as e:
            print(f"⚠️ CUDA Capability mismatch / compatibility error detected: {e}", flush=True)
            print("⚠️ Falling back to CPU mode to run safely...", flush=True)
            device = torch.device('cpu')
            
    print("🔱 NEAREST-CENTROID K-MEANS LOCKED PROTOTYPE EVALUATION SYSTEM", flush=True)
    print(f"   Device: {device}\n", flush=True)
    
    train_bases = ['EURUSD_V3_PART_1', 'EURUSD_V3_PART_2', 'EURUSD_V3_PART_3', 'EURUSD_V3_PART_4']
    val_base    = 'EURUSD_V3_PART_5'
    required_bases = train_bases + [val_base]
    
    # Check if cache files exist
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
                    
        # Verify if all missing caches were successfully created
        still_missing = []
        for base in required_bases:
            X_path = os.path.join(CACHE_DIR, f"X_{base}.npy")
            meta_path = os.path.join(CACHE_DIR, f"meta_{base}.npz")
            if not os.path.exists(X_path) or not os.path.exists(meta_path):
                still_missing.append(base)
        if still_missing:
            print(f"❌ Cache directory '{CACHE_DIR}' is missing files for: {still_missing} and source CSVs could not be found or processed!", flush=True)
            return
        else:
            print(f"✅ All required features successfully cached under '{CACHE_DIR}'!", flush=True)
            
    # 1. Load Training Data
    print("⏳ Loading & Downsampling Training data...", flush=True)
    X_train_list, Y_train_list, Y_train_cont_list, T_train_list = [], [], [], []
    
    for base in train_bases:
        X_path = os.path.join(CACHE_DIR, f"X_{base}.npy")
        meta_path = os.path.join(CACHE_DIR, f"meta_{base}.npz")
        
        if os.path.exists(X_path) and os.path.exists(meta_path):
            print(f"   📖 Processing: {base}", flush=True)
            meta = np.load(meta_path, allow_pickle=True)
            targets_cont = meta['Yr5']
            targets_cls = pips_to_class(targets_cont)
            times = meta['T']
            
            X_mmap = np.load(X_path, mmap_mode='r')
            N = X_mmap.shape[0]
            
            # Downsample sequence dimension from 295 to 10 bins
            X_ds = np.empty((N, 570), dtype=np.float32)
            chunk_size = 5000
            for i in range(0, N, chunk_size):
                end_i = min(i + chunk_size, N)
                window_slice = np.array(X_mmap[i:end_i], dtype=np.float32)
                window_slice = window_slice[:, :290, :]
                reshaped = window_slice.reshape(-1, 10, 29, 57)
                bin_means = reshaped.mean(axis=2)
                X_ds[i:end_i] = bin_means.reshape(-1, 570)
                
            X_train_list.append(X_ds)
            Y_train_list.append(targets_cls)
            Y_train_cont_list.append(targets_cont)
            T_train_list.append(times)
            gc.collect()
            
    if not X_train_list:
        print(f"❌ Error: No training cache files found in '{CACHE_DIR}'!")
        return
        
    X_train      = np.concatenate(X_train_list, axis=0)
    Y_train_cls  = np.concatenate(Y_train_list, axis=0)
    Y_train_cont = np.concatenate(Y_train_cont_list, axis=0)
    T_train      = np.concatenate(T_train_list, axis=0)
    print(f"✅ Loaded {X_train.shape[0]:,} training windows. Shape: {X_train.shape}", flush=True)
    
    # Scale features using training mean/std to stabilize Euclidean distances
    print("⏳ Scaling features (Z-Score Normalization)...", flush=True)
    X_mean = X_train.mean(axis=0, keepdims=True)
    X_std  = X_train.std(axis=0, keepdims=True) + 1e-5
    X_train_scaled = (X_train - X_mean) / X_std
    
    # ── 2. Run Class-Conditional KMeans to Build Centroids DB ──
    print(f"\n⏳ Fitting Class-Conditional MiniBatchKMeans (K_target={K_TOTAL})...", flush=True)
    t0 = time.time()
    
    # Count samples per class
    class_counts = np.bincount(Y_train_cls, minlength=31)
    
    # Allocate clusters to classes proportionally, ensuring min clusters for rare classes
    k_per_class = np.zeros(31, dtype=np.int64)
    active_classes = np.where(class_counts > 0)[0]
    
    # Proportional calculation with minimum guarantee of 10 clusters (or n_c if less)
    for c in active_classes:
        n_c = class_counts[c]
        share = (n_c / len(Y_train_cls)) * K_TOTAL
        allocated = max(10, int(round(share)))
        k_per_class[c] = min(n_c, allocated)
        
    print("   📊 Planned Centroid Distribution per Class:")
    for c in active_classes:
        print(f"     Class {c:02d} ({class_to_label(c):<20}): {class_counts[c]:>6,} samples -> {k_per_class[c]:>4} centroids", flush=True)
        
    centroids_list = []
    centroid_labels_list = []
    
    for c in active_classes:
        n_c = class_counts[c]
        k_c = k_per_class[c]
        X_c = X_train_scaled[Y_train_cls == c]
        
        if k_c == n_c:
            # No clustering needed if target cluster count equals sample count
            centroids_list.append(X_c)
        else:
            mbk = MiniBatchKMeans(n_clusters=k_c, batch_size=min(2048, n_c), random_state=42, n_init=3)
            mbk.fit(X_c)
            centroids_list.append(mbk.cluster_centers_)
            
        centroid_labels_list.append(np.full(k_c, c, dtype=np.int64))
        gc.collect()
        
    centroids = np.concatenate(centroids_list, axis=0)
    centroid_labels = np.concatenate(centroid_labels_list, axis=0)
    
    print(f"✅ Created {len(centroids):,} locked centroids in {time.time()-t0:.1f}s.", flush=True)
    
    # Convert centroids and labels to PyTorch Tensors on target device
    centroids_tensor = torch.from_numpy(centroids).to(device)
    centroid_labels_tensor = torch.from_numpy(centroid_labels).to(device)
    
    # ── 3. Evaluate Training Data (Same Data Check) ─────────────────
    print("\n🔮 Running Centroid Lookup on Training Data (Checking Memorization / Fitting)...", flush=True)
    
    # Evaluate entire training set using batch distance lookups
    all_preds_train = []
    all_confs_train = []
    t_start = time.time()
    
    for i in range(0, len(X_train_scaled), BATCH_SIZE):
        batch_end = min(i + BATCH_SIZE, len(X_train_scaled))
        X_q_b = torch.from_numpy(X_train_scaled[i:batch_end]).to(device)  # [B, 570]
        
        # Calculate pairwise distance: (Q - C)^2
        dists = torch.cdist(X_q_b, centroids_tensor) # [B, K_centroids]
        
        # Find K_NEIGHBORS closest centroids
        top_vals, top_idx = torch.topk(dists, k=K_NEIGHBORS, largest=False, dim=1)
        top_labels = centroid_labels_tensor[top_idx].cpu().numpy() # [B, K_NEIGHBORS]
        
        batch_preds, batch_confs = vote_predictions(top_labels, K_NEIGHBORS)
        all_preds_train.extend(batch_preds)
        all_confs_train.extend(batch_confs)
        del X_q_b, dists, top_vals, top_idx; gc.collect()
        
    all_preds_train = np.array(all_preds_train)
    all_confs_train = np.array(all_confs_train)
    acc_grp_train = (all_preds_train == Y_train_cls).sum() / len(Y_train_cls) * 100
    acc_dir_train = (np.sign(all_preds_train-15) == np.sign(Y_train_cls-15)).sum() / len(Y_train_cls) * 100
    
    non_flat_mask_train = (all_preds_train != 15)
    if non_flat_mask_train.sum() > 0:
        acc_dir_non_flat_train = (np.sign(all_preds_train[non_flat_mask_train]-15) == np.sign(Y_train_cls[non_flat_mask_train]-15)).sum() / non_flat_mask_train.sum() * 100
        non_flat_count_train = non_flat_mask_train.sum()
    else:
        acc_dir_non_flat_train = 0.0
        non_flat_count_train = 0
        
    print(f"\n   ╔══════════════════════════════════════════════════════════════╗")
    print(f"   ║  📊 TRAINING SET EVALUATION REPORT (SAME DATA PREDICTION)    ║")
    print(f"   ║  Exact Group Match : {acc_grp_train:6.2f}%  (31 pip groups)           ║")
    print(f"   ║  Direction Acc     : {acc_dir_train:6.2f}%  (PUMP / DUMP / Flat)      ║")
    print(f"   ║  Non-Flat Dir Acc  : {acc_dir_non_flat_train:6.2f}%  (Active Signals Only)     ║")
    print(f"   ║  Active Signals    : {non_flat_count_train:>6,}  out of {len(all_preds_train):,} total        ║")
    print(f"   ╚══════════════════════════════════════════════════════════════╝")
    
    # Proof Table for training data (last 30 samples)
    print(f"\n   🔍 PROOF TABLE — Last 30 Consecutive Candles in Training Data:")
    print(f"   {'Time':<22} | {'Real Pips':>10} | {'Real Group':<22} | {'AI Group (K-Means Locked)':<22} | Conf  | R")
    print(f"   {'─'*115}")
    start_idx_tr = max(0, len(all_preds_train) - 30)
    for idx in range(start_idx_tr, len(all_preds_train)):
        ok = '✅' if np.sign(all_preds_train[idx]-15)==np.sign(Y_train_cls[idx]-15) else '❌'
        print(f"   {str(T_train[idx])[:19]:<22} | {Y_train_cont[idx]:>+10.2f}p | {class_to_label(Y_train_cls[idx]):<22} | {class_to_label(all_preds_train[idx]):<22} | {all_confs_train[idx]*100.0:>4.1f}% | {ok}", flush=True)
    print(f"   {'─'*115}\n")
    
    # ── 4. Evaluate Validation Data (Unseen Data Check) ─────────────
    print("⏳ Checking for Validation Cache to Run Generalization Check...", flush=True)
    val_X_path = os.path.join(CACHE_DIR, f"X_{val_base}.npy")
    val_meta_path = os.path.join(CACHE_DIR, f"meta_{val_base}.npz")
    
    if os.path.exists(val_X_path) and os.path.exists(val_meta_path):
        print(f"   📖 Processing validation cache file: {val_base}", flush=True)
        meta_val     = np.load(val_meta_path, allow_pickle=True)
        Yr5_val_cont = meta_val['Yr5']
        Yg5_val_cls  = pips_to_class(Yr5_val_cont)
        T_val        = meta_val['T']
        
        X_val_mmap = np.load(val_X_path, mmap_mode='r')
        N_val = X_val_mmap.shape[0]
        
        X_val_ds = np.empty((N_val, 570), dtype=np.float32)
        chunk_size = 5000
        for i in range(0, N_val, chunk_size):
            end_i = min(i + chunk_size, N_val)
            window_slice = np.array(X_val_mmap[i:end_i], dtype=np.float32)
            window_slice = window_slice[:, :290, :]
            reshaped = window_slice.reshape(-1, 10, 29, 57)
            X_val_ds[i:end_i] = reshaped.mean(axis=2).reshape(-1, 570)
            
        X_val_ds_scaled = (X_val_ds - X_mean) / X_std
        print(f"✅ Loaded {N_val:,} validation windows. Shape: {X_val_ds_scaled.shape}", flush=True)
        
        print("\n🔮 Running Centroid Lookup on Validation Data (Unseen Data Check)...", flush=True)
        all_preds_val = []
        all_confs_val = []
        
        # Process validation in batches
        for i in range(0, N_val, BATCH_SIZE):
            batch_end = min(i + BATCH_SIZE, N_val)
            X_val_b = torch.from_numpy(X_val_ds_scaled[i:batch_end]).to(device)  # [B, 570]
            
            dists = torch.cdist(X_val_b, centroids_tensor)
            top_vals, top_idx = torch.topk(dists, k=K_NEIGHBORS, largest=False, dim=1)
            top_labels = centroid_labels_tensor[top_idx].cpu().numpy()
            
            batch_preds, batch_confs = vote_predictions(top_labels, K_NEIGHBORS)
            all_preds_val.extend(batch_preds)
            all_confs_val.extend(batch_confs)
            del X_val_b, dists, top_vals, top_idx; gc.collect()
            
        all_preds_val = np.array(all_preds_val)
        all_confs_val = np.array(all_confs_val)
        acc_grp_val = (all_preds_val == Yg5_val_cls).sum() / len(Yg5_val_cls) * 100
        acc_dir_val = (np.sign(all_preds_val-15) == np.sign(Yg5_val_cls-15)).sum() / len(Yg5_val_cls) * 100
        
        non_flat_mask_val = (all_preds_val != 15)
        if non_flat_mask_val.sum() > 0:
            acc_dir_non_flat_val = (np.sign(all_preds_val[non_flat_mask_val]-15) == np.sign(Yg5_val_cls[non_flat_mask_val]-15)).sum() / non_flat_mask_val.sum() * 100
            non_flat_count_val = non_flat_mask_val.sum()
        else:
            acc_dir_non_flat_val = 0.0
            non_flat_count_val = 0
            
        print(f"\n   ╔══════════════════════════════════════════════════════════════╗")
        print(f"   ║  📊 VALIDATION SET EVALUATION REPORT (ALL PREDICTIONS)       ║")
        print(f"   ║  Exact Group Match : {acc_grp_val:6.2f}%  (31 pip groups)           ║")
        print(f"   ║  Direction Acc     : {acc_dir_val:6.2f}%  (PUMP / DUMP / Flat)      ║")
        print(f"   ║  Non-Flat Dir Acc  : {acc_dir_non_flat_val:6.2f}%  (Active Signals Only)     ║")
        print(f"   ║  Active Signals    : {non_flat_count_val:>6,}  out of {len(all_preds_val):,} total        ║")
        print(f"   ╚══════════════════════════════════════════════════════════════╝")
        
        # ── 4b. High Confidence Filter Report ──
        high_conf_mask = (all_confs_val >= CONF_THRESHOLD)
        num_hc = high_conf_mask.sum()
        if num_hc > 0:
            pred_hc = all_preds_val[high_conf_mask]
            y_hc = Yg5_val_cls[high_conf_mask]
            acc_grp_hc = (pred_hc == y_hc).sum() / len(y_hc) * 100
            acc_dir_hc = (np.sign(pred_hc-15) == np.sign(y_hc-15)).sum() / len(y_hc) * 100
            
            non_flat_hc_mask = (pred_hc != 15)
            if non_flat_hc_mask.sum() > 0:
                acc_dir_nf_hc = (np.sign(pred_hc[non_flat_hc_mask]-15) == np.sign(y_hc[non_flat_hc_mask]-15)).sum() / non_flat_hc_mask.sum() * 100
                nf_count_hc = non_flat_hc_mask.sum()
            else:
                acc_dir_nf_hc = 0.0
                nf_count_hc = 0
                
            print(f"\n   ╔══════════════════════════════════════════════════════════════╗")
            print(f"   ║  📊 VALIDATION SET HIGH-CONFIDENCE REPORT (CONF >= {CONF_THRESHOLD*100.0:.0f}%)   ║")
            print(f"   ║  Exact Group Match : {acc_grp_hc:6.2f}%  (31 pip groups)           ║")
            print(f"   ║  Direction Acc     : {acc_dir_hc:6.2f}%  (PUMP / DUMP / Flat)      ║")
            print(f"   ║  Non-Flat Dir Acc  : {acc_dir_nf_hc:6.2f}%  (Active Signals Only)     ║")
            print(f"   ║  Active Signals    : {nf_count_hc:>6,}  out of {num_hc:,} high-conf total ║")
            print(f"   ╚══════════════════════════════════════════════════════════════╝")
        else:
            print(f"\n⚠️ No predictions met the high-confidence threshold of {CONF_THRESHOLD*100.0:.0f}%", flush=True)
            
        # Show Proof Table for validation data (last 30 samples)
        print(f"\n   🔍 PROOF TABLE — Last 30 Consecutive Candles in Validation Data:")
        print(f"   {'Time':<22} | {'Real Pips':>10} | {'Real Group':<22} | {'AI Group (K-Means Locked)':<22} | Conf  | R")
        print(f"   {'─'*115}")
        start_idx_val = max(0, len(all_preds_val) - 30)
        for idx in range(start_idx_val, len(all_preds_val)):
            ok = '✅' if np.sign(all_preds_val[idx]-15)==np.sign(Yg5_val_cls[idx]-15) else '❌'
            print(f"   {str(T_val[idx])[:19]:<22} | {Yr5_val_cont[idx]:>+10.2f}p | {class_to_label(Yg5_val_cls[idx]):<22} | {class_to_label(all_preds_val[idx]):<22} | {all_confs_val[idx]*100.0:>4.1f}% | {ok}", flush=True)
        print(f"   {'─'*115}\n")
        
    else:
        print("\n⚠️ Note: Validation cache files not found. Skipping validation evaluation.", flush=True)
        
    print(f"✅ KMeans Locked evaluation finished in {time.time()-t_start:.1f}s!", flush=True)

if __name__ == "__main__":
    run_kmeans_evaluation()
