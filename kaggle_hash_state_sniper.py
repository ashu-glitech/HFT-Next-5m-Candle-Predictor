import numpy as np
import os, time, gc
from sklearn.cluster import MiniBatchKMeans

# ── CONFIG ───────────────────────────────────────────────────────
CACHE_DIR       = '/kaggle/working/feat_cache'
K_CLUSTERS      = 2000  # Upgraded cluster count for high resolution states
SEQ_LEN         = 295
FLAT_THRESHOLD  = 0.38  # Tunable: Flat prediction threshold to filter out noise
TOP_M_NEIGHBORS = 5     # Soft lookup neighbor count to "keep checking" next matches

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

# ── MAIN PIPELINE ─────────────────────────────────────────────────
def run_hash_state_matching():
    print("🔱 SNIPER-HASH | UPGRADED SOFT-NEIGHBOR STATE LOOKUP", flush=True)
    
    # ── 1. Find Caches ────────────────────────────────────────────
    if not os.path.exists(CACHE_DIR):
        print(f"❌ Cache directory '{CACHE_DIR}' not found. Please run the TCN preprocessor first!", flush=True)
        return
        
    files = sorted([f for f in os.listdir(CACHE_DIR) if f.endswith('.npy')])
    train_bases = ['EURUSD_V3_PART_1', 'EURUSD_V3_PART_2', 'EURUSD_V3_PART_3', 'EURUSD_V3_PART_4']
    val_base    = 'EURUSD_V3_PART_5'
    
    # ── 2. Load and Downsample Training Data (RAM-Safe) ───────────
    print("\n⏳ Loading & Downsampling Training data to compress dimensions...", flush=True)
    X_train_list, Y_train_list = [], []
    t0 = time.time()
    
    for base in train_bases:
        X_path = os.path.join(CACHE_DIR, f"X_{base}.npy")
        meta_path = os.path.join(CACHE_DIR, f"meta_{base}.npz")
        
        if os.path.exists(X_path) and os.path.exists(meta_path):
            print(f"   📖 Processing: {base}", flush=True)
            # Load metadata
            meta = np.load(meta_path, allow_pickle=True)
            targets = pips_to_class(meta['Yr5'])
            
            # Load memory-mapped features
            X_mmap = np.load(X_path, mmap_mode='r')
            N = X_mmap.shape[0]
            
            # To save RAM and speed up clustering, we downsample time resolution from 295s to 10 time bins
            # Shape change: (N, 295, 57) -> (N, 10, 57) -> (N, 570)
            X_ds = np.empty((N, 570), dtype=np.float32)
            
            # Process in chunks of 5000 to keep CPU memory clean
            chunk_size = 5000
            for i in range(0, N, chunk_size):
                end_i = min(i + chunk_size, N)
                window_slice = np.array(X_mmap[i:end_i], dtype=np.float32)  # [B, 295, 57]
                window_slice = window_slice[:, :290, :]  # [B, 290, 57]
                reshaped = window_slice.reshape(-1, 10, 29, 57)
                bin_means = reshaped.mean(axis=2)  # [B, 10, 57]
                X_ds[i:end_i] = bin_means.reshape(-1, 570)
                
            X_train_list.append(X_ds)
            Y_train_list.append(targets)
            gc.collect()

    if not X_train_list:
        print("❌ No training cache files found!", flush=True)
        return
        
    X_train = np.concatenate(X_train_list, axis=0)
    Y_train = np.concatenate(Y_train_list, axis=0)
    print(f"✅ Loaded {X_train.shape[0]:,} training windows. Shape: {X_train.shape}", flush=True)
    
    # ── 3. Cluster Ticks into "State Hash Codes" via K-Means ──────
    print(f"\n🔮 Clustering market states into {K_CLUSTERS} Hash Codes (MiniBatchKMeans)...", flush=True)
    kmeans = MiniBatchKMeans(n_clusters=K_CLUSTERS, batch_size=4000, random_state=42, n_init=3)
    train_hash_codes = kmeans.fit_predict(X_train)
    print("✅ Market states successfully hashed!", flush=True)
    
    # ── 4. Build Lookup Table (State Hash Code -> Class Probability) ──
    print("\n📊 Building Hash Lookup Table...", flush=True)
    lookup_counts = np.zeros((K_CLUSTERS, 31), dtype=np.int32)
    for state_id, target in zip(train_hash_codes, Y_train):
        lookup_counts[state_id, target] += 1
        
    # Convert counts to probabilities (add small epsilon to avoid divide by zero)
    lookup_probs = lookup_counts / (lookup_counts.sum(axis=1, keepdims=True) + 1e-6)
    
    # Calculate overall class frequencies (base rates) in training dataset
    class_counts = np.bincount(Y_train, minlength=31)
    class_freqs = class_counts / (class_counts.sum() + 1e-6)
    
    # ── 5. Process Validation Data ────────────────────────────────
    val_X_path = os.path.join(CACHE_DIR, f"X_{val_base}.npy")
    val_meta_path = os.path.join(CACHE_DIR, f"meta_{val_base}.npz")
    
    if not os.path.exists(val_X_path) or not os.path.exists(val_meta_path):
        print(f"❌ Validation cache not found for {val_base}!", flush=True)
        return
        
    meta_val = np.load(val_meta_path, allow_pickle=True)
    Yr5_val  = meta_val['Yr5']
    Yg5_val  = pips_to_class(Yr5_val)
    T_val    = meta_val['T']
    
    X_val_mmap = np.load(val_X_path, mmap_mode='r')
    N_val = X_val_mmap.shape[0]
    
    # Downsample validation set identically
    X_val_ds = np.empty((N_val, 570), dtype=np.float32)
    chunk_size = 5000
    for i in range(0, N_val, chunk_size):
        end_i = min(i + chunk_size, N_val)
        window_slice = np.array(X_val_mmap[i:end_i], dtype=np.float32)
        window_slice = window_slice[:, :290, :]
        reshaped = window_slice.reshape(-1, 10, 29, 57)
        X_val_ds[i:end_i] = reshaped.mean(axis=2).reshape(-1, 570)
        
    # ── 6. Soft Neighbor Lookup & Probability Pooling ─────────────
    print(f"\n⚡ Performing Soft-Neighbor lookup on Top {TOP_M_NEIGHBORS} states...", flush=True)
    # Get distance from validation samples to all cluster centers
    val_dists = kmeans.transform(X_val_ds)  # [N_val, K_CLUSTERS]
    
    # Find top M closest cluster indices
    top_M_indices = np.argsort(val_dists, axis=1)[:, :TOP_M_NEIGHBORS]  # [N_val, TOP_M_NEIGHBORS]
    top_M_dists = np.take_along_axis(val_dists, top_M_indices, axis=1)  # [N_val, TOP_M_NEIGHBORS]
    
    # Calculate inverse-distance weights
    weights = 1.0 / (top_M_dists + 1e-5)
    weights /= weights.sum(axis=1, keepdims=True)  # [N_val, TOP_M_NEIGHBORS]
    
    # Retrieve lookup probabilities for these clusters
    top_M_probs = lookup_probs[top_M_indices]  # [N_val, TOP_M_NEIGHBORS, 31]
    
    # Blended probability distribution
    val_probs = np.sum(top_M_probs * weights[:, :, np.newaxis], axis=1)  # [N_val, 31]
    
    # Compute frequency-normalized probabilities for group magnitude selection
    val_norm_probs = val_probs / (class_freqs + 1e-6)
    
    # Directional pooling (uses raw probabilities to determine direction):
    # Classes 0 to 14: DUMP, Class 15: Flat, Classes 16 to 30: PUMP
    p_dump = val_probs[:, :15].sum(axis=1)    # [N_val]
    p_flat = val_probs[:, 15]                 # [N_val]
    p_pump = val_probs[:, 16:].sum(axis=1)    # [N_val]
    
    # Resolve predictions using direction pooling first
    val_preds = np.zeros(N_val, dtype=np.int64)
    val_confs = np.zeros(N_val, dtype=np.float32)
    
    for idx in range(N_val):
        prob_dump = p_dump[idx]
        prob_flat = p_flat[idx]
        prob_pump = p_pump[idx]
        
        # 1. If Flat is dominant or above FLAT_THRESHOLD, predict Flat
        if prob_flat >= FLAT_THRESHOLD:
            val_preds[idx] = 15
            val_confs[idx] = prob_flat
        # 2. If active direction is PUMP
        elif prob_pump > prob_dump:
            # Find the best pump class using normalized probabilities (avoids major class bias)
            best_pump_sub = np.argmax(val_norm_probs[idx, 16:])
            val_preds[idx] = 16 + best_pump_sub
            val_confs[idx] = prob_pump
        # 3. If active direction is DUMP
        else:
            # Find the best dump class using normalized probabilities (avoids major class bias)
            best_dump_sub = np.argmax(val_norm_probs[idx, :15])
            val_preds[idx] = best_dump_sub
            val_confs[idx] = prob_dump
            
    # ── 7. Evaluate ───────────────────────────────────────────────
    acc_grp = (val_preds == Yg5_val).sum() / len(Yg5_val) * 100
    acc_dir = (np.sign(val_preds - 15) == np.sign(Yg5_val - 15)).sum() / len(Yg5_val) * 100
    
    # Custom Evaluation excluding Flat predictions
    non_flat_mask = (val_preds != 15)
    if non_flat_mask.sum() > 0:
        non_flat_preds = val_preds[non_flat_mask]
        non_flat_targets = Yg5_val[non_flat_mask]
        acc_dir_non_flat = (np.sign(non_flat_preds - 15) == np.sign(non_flat_targets - 15)).sum() / len(non_flat_targets) * 100
        non_flat_count = non_flat_mask.sum()
    else:
        acc_dir_non_flat = 0.0
        non_flat_count = 0
        
    print(f"\n   ╔══════════════════════════════════════════════════════════════╗", flush=True)
    print(f"   ║  📊 HASH CODE LOOKUP REPORT (UNSEEN PART_5 DATA)              ║", flush=True)
    print(f"   ║  Exact Group Match    : {acc_grp:6.2f}%  (31 pip groups)         ║", flush=True)
    print(f"   ║  Overall Direction Acc: {acc_dir:6.2f}%  (PUMP / DUMP / Flat)    ║", flush=True)
    print(f"   ║  Non-Flat Dir Acc     : {acc_dir_non_flat:6.2f}%  (Active Signals Only)   ║", flush=True)
    print(f"   ║  Total Active Signals : {non_flat_count:<5d}  / {N_val:<5d}                   ║", flush=True)
    print(f"   ╚══════════════════════════════════════════════════════════════╝", flush=True)
    
    # Proof Table
    print(f"\n   🔍 PROOF TABLE — Last 15 Consecutive Candles in Unseen Data:", flush=True)
    print(f"   {'Time':<22} | {'Real Pips':>10} | {'Real Group':<22} | {'AI Group (Hash)':<22} | Conf  | R", flush=True)
    print(f"   {'─'*101}", flush=True)
    
    start_idx = max(0, N_val - 15)
    for idx in range(start_idx, N_val):
        ok = '✅' if np.sign(val_preds[idx]-15)==np.sign(Yg5_val[idx]-15) else '❌'
        print(f"   {str(T_val[idx])[:19]:<22} | {Yr5_val[idx]:>+10.2f}p | {class_to_label(Yg5_val[idx]):<22} | {class_to_label(val_preds[idx]):<22} | {val_confs[idx]*100:>4.1f}% | {ok}", flush=True)
    print(f"   {'─'*101}\n", flush=True)
    print(f"✅ Finished in {time.time()-t0:.1f}s!", flush=True)

if __name__ == "__main__":
    run_hash_state_matching()
