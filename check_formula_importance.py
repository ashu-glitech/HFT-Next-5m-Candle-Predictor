import numpy as np
import os, glob
import pandas as pd
import xgboost as xgb
import torch

# Config
required_bases = ['EURUSD_V3_PART_1', 'EURUSD_V3_PART_2', 'EURUSD_V3_PART_3', 'EURUSD_V3_PART_4']

def find_cache_dir():
    # Try default paths first
    for path in ['./feat_cache', '/kaggle/working/feat_cache']:
        if os.path.exists(path) and os.path.exists(os.path.join(path, "X_EURUSD_V3_PART_1.npy")):
            return path
            
    # Scan recursively
    search_roots = ['/kaggle/input', '.']
    for r_dir in search_roots:
        if os.path.exists(r_dir):
            for root, dirs, files in os.walk(r_dir):
                if "X_EURUSD_V3_PART_1.npy" in files and "meta_EURUSD_V3_PART_1.npz" in files:
                    return root
    return None

def find_csv_path():
    # Scan recursively for EURUSD_V3_PART_1.csv
    search_roots = ['/kaggle/input', '.']
    for r_dir in search_roots:
        if os.path.exists(r_dir):
            for root, dirs, files in os.walk(r_dir):
                for f in files:
                    if f.lower() == "eurusd_v3_part_1.csv":
                        return os.path.join(root, f)
    return None

def pips_to_class(pips):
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

feature_names = [
    "5s Return (Velocity)",                  # 0
    "15s Return (Velocity)",                 # 1
    "60s Return (Velocity)",                 # 2
    "15s Std of 5s Returns (Volatility)",    # 3
    "15s Max of 5s Returns",                 # 4
    "10s Return (Velocity)",                 # 5
    "15s Var of 5s Returns",                 # 6
    "Return Acceleration (5s)",              # 7
    "Return Acceleration (15s)",             # 8
    "15s Price Std Dev",                     # 9
    "15s Max Return Acceleration",           # 10
    "Volume-Weighted Acceleration",          # 11
    "Normalized Return Ratio",               # 12
    "Standardized Acceleration",             # 13
    "Return Jerk (Whipsaw Force)",           # 14
    "15s Max Jerk (Spike Force)",            # 15
    "15s Std of Jerk",                      # 16
    "30s Std of Jerk",                      # 17
    "Absolute 5s Return",                    # 18
    "Log Ask Volume",                        # 19
    "Log Bid Volume",                        # 20
    "5s Mean Bid-Ask Spread",                # 21
    "5s Mean Returns",                       # 22
    "15s Mean Returns",                      # 23
    "20s Rolling Mean OFI (Order Flow)",     # 24
    "20s Rolling Var OFI",                   # 25
    "50s Volume Imbalance Ratio",            # 26
    "Amihud Market Illiquidity",             # 27
    "Raw OFI Sum",                           # 28
    "Ask/Bid Volume Ratio",                  # 29
    "5s Mean Time Variance",                 # 30
    "15s Mean Time Variance",                # 31
    "100s Hurst Exponent (Trendiness)",      # 32
    "50s Rolling Return Variance",           # 33
    "Short-to-Long Volatility Ratio",        # 34
    "50s Hurst Exponent",                    # 35
    "20s Rolling Return Variance",           # 36
    "20s Return Sign Consistency",           # 37
    "50s Return Sign Consistency",           # 38
    "100s Return Sign Consistency",          # 39
    "20s Return (Velocity)",                 # 40
    "30s Return (Velocity)",                 # 41
    "45s Return (Velocity)",                 # 42
    "90s Return (Velocity)",                 # 43
    "120s Return (Velocity)",                # 44
    "180s Return (Velocity)",                # 45
    "240s Return (Velocity)",                # 46
    "290s Return (Velocity)",                # 47
    "Spread to Rolling Mean Ratio",          # 48
    "500s Rolling Return Std Dev",           # 49
    "50s Realized Volatility",               # 50
    "Normalized Absolute Return",            # 51
    "OFI Normalized by Volatility",          # 52
    "Price Z-Score",                         # 53
    "Log Volume Normalized Return",          # 54
    "Price Distance to High/Low",            # 55
    "OFI Normalized by Abs Return",          # 56
    "VWAP Gravity (Rubber-band Effect)",     # 57
    "CVD Divergence (Whale Traps)",          # 58
    "Shannon Entropy of returns",            # 59
    "Micro-Price Equilibrium",               # 60
    "Hawkes Process Intensity (Cluster Speed)", # 61
    "OFI Acceleration",                      # 62
    "Volatility Squeeze Indicator",          # 63
]

def calculate_features_from_csv(csv_path):
    print(f"ℹ️ Found source CSV: {csv_path}")
    print("⏳ Loading subset of CSV file...")
    # Load first 150k rows for quick execution
    df = pd.read_csv(csv_path, nrows=150000)
    
    for col in ['ask','bid','bid_vol','ask_vol']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').astype(np.float32)
    df['dt'] = pd.to_datetime(df['datetime'], errors='coerce', format='ISO8601')
    df.dropna(subset=['dt'], inplace=True)
    df.sort_values('dt', inplace=True)
    df.reset_index(drop=True, inplace=True)
    
    df['mid'] = (df['ask'] + df['bid']) / 2
    df['spread'] = (df['ask'] - df['bid']) * 100000
    bid_p = df['bid'].shift(1); ask_p = df['ask'].shift(1)
    ofi  = np.where(df['bid']>bid_p, df['bid_vol'], np.where(df['bid']<bid_p, -df['bid_vol'], 0))
    ofi += np.where(df['ask']<ask_p, df['ask_vol'], np.where(df['ask']>ask_p, -df['ask_vol'], 0))
    df['ofi'] = ofi.astype(np.float32)
    
    df.set_index('dt', inplace=True); df.sort_index(inplace=True)
    df['dt_var'] = df.index.to_series().diff().dt.total_seconds().fillna(0).values
    
    print("⏳ Resampling to 1-second ticks...")
    df_1s = df.resample('1s').agg({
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
    }).ffill()
    df_1s.fillna(0, inplace=True)
    
    N_rows = len(df_1s)
    feat_np = np.zeros((N_rows, 64), dtype=np.float32)
    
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
    
    feat_np[:, 40] = (df_1s['mid_last'].diff(20).fillna(0) * 100000).astype(np.float32)
    feat_np[:, 41] = (df_1s['mid_last'].diff(30).fillna(0) * 100000).astype(np.float32)
    feat_np[:, 42] = (df_1s['mid_last'].diff(45).fillna(0) * 100000).astype(np.float32)
    feat_np[:, 43] = (df_1s['mid_last'].diff(90).fillna(0) * 100000).astype(np.float32)
    feat_np[:, 44] = (df_1s['mid_last'].diff(120).fillna(0) * 100000).astype(np.float32)
    feat_np[:, 45] = (df_1s['mid_last'].diff(180).fillna(0) * 100000).astype(np.float32)
    feat_np[:, 46] = (df_1s['mid_last'].diff(240).fillna(0) * 100000).astype(np.float32)
    feat_np[:, 47] = (df_1s['mid_last'].diff(290).fillna(0) * 100000).astype(np.float32)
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
    
    targets_cont = (df_1s['mid_last'].shift(-300) - df_1s['mid_last']).values * 100000
    
    valid_idx = ~np.isnan(targets_cont)
    X = feat_np[valid_idx]
    Y = pips_to_class(targets_cont[valid_idx])
    
    print("✅ Feature calculation complete.")
    return X, Y

def main():
    CACHE_DIR = find_cache_dir()
    
    # Verify shape of cache files first
    cache_valid = True
    for base in required_bases:
        X_path = os.path.join(CACHE_DIR, f"X_{base}.npy") if CACHE_DIR else None
        if X_path and os.path.exists(X_path):
            try:
                X_mmap_test = np.load(X_path, mmap_mode='r')
                if X_mmap_test.shape[2] != 64:
                    print(f"⚠️ Cache shape mismatch ({X_mmap_test.shape[2]} vs 64). Forcing CSV fallback...")
                    cache_valid = False
                    break
            except Exception:
                cache_valid = False
                break
    
    if not cache_valid:
        CACHE_DIR = None
            
    if CACHE_DIR is not None:
        print(f"ℹ️ Found pre-existing cache directory: '{CACHE_DIR}'")
        print("⏳ Scanning cache files to load training data...")
        X_train_list, Y_train_list = [], []
        chunk_size = 5000
        
        for base in required_bases:
            X_path = os.path.join(CACHE_DIR, f"X_{base}.npy")
            meta_path = os.path.join(CACHE_DIR, f"meta_{base}.npz")
            
            if not os.path.exists(X_path):
                print(f"❌ Cache file not found: {X_path}")
                return
                
            meta = np.load(meta_path, allow_pickle=True)
            targets_cont = meta['Yr5']
            targets_cls = pips_to_class(targets_cont)
            
            X_mmap = np.load(X_path, mmap_mode='r')
            N = X_mmap.shape[0]
            
            X_ds = np.empty((N, 640), dtype=np.float32)
            for i in range(0, N, chunk_size):
                end_i = min(i + chunk_size, N)
                window_slice = np.array(X_mmap[i:end_i], dtype=np.float32)
                window_slice = window_slice[:, :290, :]
                reshaped = window_slice.reshape(-1, 10, 29, 64)
                X_ds[i:end_i] = reshaped.mean(axis=2).reshape(-1, 640)
                
            X_train_list.append(X_ds)
            Y_train_list.append(targets_cls)
            
        X_train = np.concatenate(X_train_list, axis=0)
        Y_train = np.concatenate(Y_train_list, axis=0)
        print(f"✅ Loaded {X_train.shape[0]:,} training windows of size 640 features.")
        
        # Downsample for quick training
        max_samples = 25000
        if len(X_train) > max_samples:
            print(f"⏳ Downsampling from {len(X_train):,} to {max_samples:,} samples for rapid execution...")
            np.random.seed(42)
            indices = np.random.choice(len(X_train), max_samples, replace=False)
            X_train = X_train[indices]
            Y_train = Y_train[indices]
            print("✅ Downsampling complete.")
            
        # Modulo mapping helper for 640 features -> 64 base features
        use_mapping = True
        
    else:
        print("ℹ️ Pre-compiled cache (.npy) not found. Checking for raw CSV source files...")
        csv_path = find_csv_path()
        if csv_path is None:
            print("❌ Could not find either the cache directory or any EURUSD_V3_PART_1.csv file under '/kaggle/input' or '.'")
            return
            
        X_train, Y_train = calculate_features_from_csv(csv_path)
        use_mapping = False
        
    print("\n⏳ Fitting raw XGBoost classifier to compute feature importance...")
    xgb_device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = xgb.XGBClassifier(
        n_estimators=30,
        max_depth=4,
        learning_rate=0.1,
        tree_method='hist',
        device=xgb_device,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, Y_train)
    print("✅ Model fit complete!")
    
    # Calculate feature importances
    importances = model.feature_importances_
    
    if use_mapping:
        # Map the 640 features back to the 64 base formulas (averaging across the 10 timeframes)
        base_importances = np.zeros(64)
        for idx in range(640):
            base_idx = idx % 64
            base_importances[base_idx] += importances[idx]
        base_importances /= 10.0
    else:
        # Features are already 64 dimensional
        base_importances = importances
    
    # Sort and print
    sorted_indices = np.argsort(base_importances)[::-1]
    
    print("\n🏆 TOP 20 MOST IMPORTANT FORMULAS DRIVING THE MODEL:")
    print("┌──────┬──────────────────────────────────────────────────┬─────────────────┐")
    print("│ Rank │ Formula Name                                     │ Avg Importance  │")
    print("├──────┼──────────────────────────────────────────────────┼─────────────────┤")
    for rank, idx in enumerate(sorted_indices[:20], 1):
        name = feature_names[idx]
        imp = base_importances[idx]
        print(f"│ {rank:>4} │ {name:<48} │ {imp*100:>13.4f}% │")
    print("└──────┴──────────────────────────────────────────────────┴─────────────────┘")
    
if __name__ == '__main__':
    main()
