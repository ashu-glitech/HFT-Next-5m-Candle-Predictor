import pandas as pd
import numpy as np
import torch
import os, time, gc

# ── CONFIG ───────────────────────────────────────────────────────
BATCH_SIZE      = 128  # Validation batch size for distance calculations
CACHE_DIR       = '/kaggle/working/feat_cache'  # Same cache directory
SEQ_LEN         = 295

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

# ── FEATURE EXTRACTION ──────────────────────────────────────────────
def extract_and_cache(path, cache_dir):
    os.makedirs(cache_dir, exist_ok=True)
    base      = os.path.splitext(os.path.basename(path))[0]
    X_path    = os.path.join(cache_dir, f"X_{base}.npy")
    meta_path = os.path.join(cache_dir, f"meta_{base}.npz")
    temp_feat_path = os.path.join(cache_dir, f"temp_feat_{base}.npy")

    if os.path.exists(X_path) and os.path.exists(meta_path):
        print(f"   ✅ Cache found: {base} — skipping extraction.", flush=True)
        return X_path, meta_path

    t0 = time.time()
    gc.collect()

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
        
        # Single-pass resampling for 6x memory and speed optimization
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
    
    # RAM OPTIMIZATION: Write features directly to a disk memmap file in column contiguous order.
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
    del X_windows
    del feat_np
    gc.collect()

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

# ── MAIN RUNNER ───────────────────────────────────────────────────
def run_memory_lookup():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type == 'cuda':
        try:
            # Test if CUDA kernel can be compiled/run
            test_t = torch.zeros(1, device=device)
            del test_t
        except Exception as e:
            print(f"   ⚠️ CUDA is available (device: {torch.cuda.get_device_name(0)}) but incompatible with this PyTorch version!", flush=True)
            print(f"      Details: {e}", flush=True)
            print("   ⚠️ Falling back to CPU execution. (NOTE: CPU is much slower!)", flush=True)
            print("   💡 TIP: In Kaggle, click on the three dots at the top-right -> Accelerator -> change to 'GPU T4' (fully compatible with this PyTorch installation).", flush=True)
            device = torch.device('cpu')

    print(f"🔱 MEMORY-LOOKUP SNIPER | PURE TEMPLATE MATCHING (GPU/CPU)", flush=True)
    print(f"   Device: {device}\n", flush=True)

    # ── Auto-Detect CSV Datasets ──────────────────────────────────
    csvs = sorted([os.path.join(r, f) for r, _, files in os.walk('/kaggle/input') for f in files if f.endswith('.csv')])
    if len(csvs) < 2:
        csvs = sorted([os.path.join(r, f) for r, _, files in os.walk('.') for f in files if f.endswith('.csv')])
    if len(csvs) < 2:
        print("❌ Error: Need at least 2 CSV files to split into Train & Test (e.g. PART_1 to PART_5)!", flush=True)
        return

    train_csvs = csvs[:-1]
    test_csvs  = [csvs[-1]]

    # Ensure Cache Directory exists
    os.makedirs(CACHE_DIR, exist_ok=True)

    # Cache Train Datasets
    print(f"📦 PHASE 1: Checking & Extracting Cache Files...", flush=True)
    all_cache = {}
    for path in train_csvs + test_csvs:
        base = os.path.splitext(os.path.basename(path))[0]
        X_path = os.path.join(CACHE_DIR, f"X_{base}.npy")
        meta_path = os.path.join(CACHE_DIR, f"meta_{base}.npz")
        
        if not os.path.exists(X_path) or not os.path.exists(meta_path):
            print(f"   ⏳ Cache not found for {base}. Starting extraction...", flush=True)
            extract_and_cache(path, CACHE_DIR)
        else:
            print(f"   ✅ Cache already exists: {base}", flush=True)
        all_cache[base] = (X_path, meta_path)

    # Map Train Cache into GPU Memory-Friendly structure (0 CPU RAM)
    X_train_mmaps, Y_train_list = [], []
    train_lengths = []
    print("\n⏳ Mapping 4 years of training memory (0 CPU RAM footprint)...", flush=True)
    for path in train_csvs:
        base = os.path.splitext(os.path.basename(path))[0]
        X_path, meta_path = all_cache[base]
        
        # Load metadata (small 1D arrays, safe for RAM)
        meta = np.load(meta_path, allow_pickle=True)
        targets = pips_to_class(meta['Yr5'])
        
        # Map features (mmap_mode='r' does NOT load features into RAM!)
        X_mmap = np.load(X_path, mmap_mode='r')
        X_train_mmaps.append(X_mmap)
        Y_train_list.append(targets)
        train_lengths.append(X_mmap.shape[0])
        gc.collect()

    Y_train = np.concatenate(Y_train_list, axis=0)
    Y_train_tensor = torch.from_numpy(Y_train)
    N_tr = sum(train_lengths)
    print(f"✅ Combined mapped train dataset size: {N_tr:,} candles", flush=True)

    # Map Validation Cache (0 CPU RAM)
    val_base = os.path.splitext(os.path.basename(test_csvs[0]))[0]
    print(f"\n⏳ Mapping unseen validation data ({val_base})...", flush=True)
    val_X_path, val_meta_path = all_cache[val_base]

    meta_val = np.load(val_meta_path, allow_pickle=True)
    Yr5_val  = meta_val['Yr5']
    Yg5_val  = pips_to_class(Yr5_val)
    T_val    = meta_val['T']
    
    # Map validation features (0 CPU RAM)
    X_val_mmap = np.load(val_X_path, mmap_mode='r')
    N_val = X_val_mmap.shape[0]
    print(f"✅ Loaded Validation: {N_val:,} candles", flush=True)

    D = SEQ_LEN * 57
    
    print(f"\n🚀 Running pairwise distance matching on {device}...", flush=True)
    t0 = time.time()
    
    all_preds = []
    
    # We process validation samples in batches
    for i in range(0, N_val, BATCH_SIZE):
        batch_end = min(i + BATCH_SIZE, N_val)
        B = batch_end - i
        
        # Load validation batch from disk, reshape and send to GPU as float32
        val_batch_np = np.array(X_val_mmap[i:batch_end], dtype=np.float32)
        X_v_b = torch.from_numpy(val_batch_np.reshape(B, D)).to(device)  # [B, D]
        
        # We will track the minimum distance and corresponding index for this batch
        min_dists = torch.full((B,), float('inf'), device=device)
        best_indices = torch.zeros((B,), dtype=torch.long, device=device)
        
        # Stream train database directly from disk memmaps in chunks of 20,000 to GPU to fit in VRAM
        chunk_size = 20000
        global_offset = 0
        for X_tr_mmap in X_train_mmaps:
            N_file = X_tr_mmap.shape[0]
            for j in range(0, N_file, chunk_size):
                chunk_end = min(j + chunk_size, N_file)
                Chunk_N = chunk_end - j
                
                # Load training chunk from disk, reshape and send to GPU as float32
                chunk_np = np.array(X_tr_mmap[j:chunk_end], dtype=np.float32)
                X_tr_chunk = torch.from_numpy(chunk_np.reshape(Chunk_N, D)).to(device)  # [Chunk_N, D]
                
                # Compute distances: (V - T)^2 = V^2 + T^2 - 2 * V @ T^T
                val_sq = (X_v_b ** 2).sum(dim=1, keepdim=True)  # [B, 1]
                tr_sq = (X_tr_chunk ** 2).sum(dim=1, keepdim=True).T  # [1, Chunk_N]
                
                # pairwise distances squared
                dists = val_sq + tr_sq - 2.0 * torch.matmul(X_v_b, X_tr_chunk.T)
                
                # Clamp to 0 in case of minor numerical precision issues
                dists = torch.clamp(dists, min=0.0)
                
                # Find closest in this chunk
                chunk_min_vals, chunk_min_idx = torch.min(dists, dim=1)
                
                # Update global bests
                update_mask = chunk_min_vals < min_dists
                min_dists = torch.where(update_mask, chunk_min_vals, min_dists)
                best_indices = torch.where(update_mask, chunk_min_idx + (j + global_offset), best_indices)
                
                del chunk_np, X_tr_chunk, dists; gc.collect()
                if torch.cuda.is_available(): torch.cuda.empty_cache()
            global_offset += N_file

        # Get the labels for the best indices
        batch_preds = Y_train_tensor[best_indices.cpu()]
        all_preds.extend(batch_preds.tolist())
        
        del X_v_b; gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        
        if (i // BATCH_SIZE) % 5 == 0 or batch_end == N_val:
            print(f"   Processed {batch_end:,}/{N_val:,} candles ({100*batch_end/N_val:.1f}%) in {time.time()-t0:.1f}s", flush=True)

    pred_5m = np.array(all_preds)
    acc_grp = (pred_5m == Yg5_val).sum() / len(Yg5_val) * 100
    acc_dir = (np.sign(pred_5m-15) == np.sign(Yg5_val-15)).sum() / len(Yg5_val) * 100

    print(f"\n   ╔══════════════════════════════════════════════════════════════╗", flush=True)
    print(f"   ║  📊 MEMORY LOOKUP SNIPER REPORT (UNSEEN PART_5 DATA)          ║", flush=True)
    print(f"   ║  Exact Group Match : {acc_grp:6.2f}%  (31 pip groups)           ║", flush=True)
    print(f"   ║  Direction Acc     : {acc_dir:6.2f}%  (PUMP / DUMP / Flat)      ║", flush=True)
    print(f"   ╚══════════════════════════════════════════════════════════════╝", flush=True)

    # ── PROOF TABLE (Latest 15 consecutive candles in time order) ──
    print(f"\n   🔍 PROOF TABLE — Last 15 Consecutive Candles in Unseen Data:", flush=True)
    print(f"   {'Time':<22} | {'Real Pips':>10} | {'Real Group':<22} | {'AI Group':<22} | R", flush=True)
    print(f"   {'─'*95}", flush=True)

    start_idx = max(0, N_val - 15)
    for idx in range(start_idx, N_val):
        ok = '✅' if np.sign(pred_5m[idx]-15)==np.sign(Yg5_val[idx]-15) else '❌'
        print(f"   {str(T_val[idx])[:19]:<22} | {Yr5_val[idx]:>+10.2f}p | {class_to_label(Yg5_val[idx]):<22} | {class_to_label(pred_5m[idx]):<22} | {ok}", flush=True)
    print(f"   {'─'*95}\n", flush=True)
    print(f"✅ Memory matching lookup finished in {time.time()-t0:.1f}s!", flush=True)

if __name__ == "__main__":
    run_memory_lookup()
