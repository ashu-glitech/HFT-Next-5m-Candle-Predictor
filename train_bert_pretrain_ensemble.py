import numpy as np
import os, time, gc
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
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
SEQ_LEN              = 590
PRETRAIN_EPOCHS      = 10
FINETUNE_EPOCHS      = 100
LEARNING_RATE        = 0.001
DEVICE               = 'cuda' if torch.cuda.is_available() else 'cpu'
SEED                 = 42

def pips_to_3class(pips):
    classes = np.ones_like(pips, dtype=np.int64)   # default FLAT (1)
    classes[pips >  0.4] = 2   # UP
    classes[pips < -0.4] = 0   # DOWN
    return classes

def pips_to_class(pips):
    classes = np.ones_like(pips, dtype=np.int64)   # default FLAT (1)
    classes[pips >  0.4] = 2   # PUMP
    classes[pips < -0.4] = 0   # DUMP
    return classes

def class_to_label(c):
    labels = {
        1: "Flat",
        2: "PUMP",
        0: "DUMP"
    }
    return labels.get(c, "Unknown")

# ── FEATURE EXTRACTION ───────────────────────────────────────────────
def extract_and_cache(path, cache_dir, custom_base=None):
    os.makedirs(cache_dir, exist_ok=True)
    base      = custom_base if custom_base else os.path.splitext(os.path.basename(path))[0]
    X_g_path  = os.path.join(cache_dir, f"X_global_{base}.npy")
    X_l_path  = os.path.join(cache_dir, f"X_local_{base}.npy")
    meta_path = os.path.join(cache_dir, f"meta_{base}.npz")
    temp_feat_path = os.path.join(cache_dir, f"temp_feat_{base}.npy")

    # Clean up old massive caches
    old_x_path = os.path.join(cache_dir, f"X_{base}.npy")
    if os.path.exists(old_x_path):
        try: os.remove(old_x_path)
        except: pass

    if os.path.exists(X_g_path) and os.path.exists(X_l_path) and os.path.exists(meta_path):
        return X_g_path, X_l_path, meta_path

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
    
    # ── INSTITUTIONAL HFT REVERSAL METRICS ──
    # 1. Cumulative Volume Delta (CVD) Divergence
    cvd_60 = (df_1s['ask_vol_sum'] - df_1s['bid_vol_sum']).rolling(60, min_periods=1).sum()
    feat_np[:, 13] = cvd_60.fillna(0).astype(np.float32)
    feat_np[:, 14] = (cvd_60.diff(5).fillna(0) - feat_0).astype(np.float32)
    
    # 2. OFI Z-Score (Liquidity Vacuum Detection)
    ofi_rolling_mean = df_1s['ofi_sum'].rolling(60, min_periods=1).mean()
    ofi_rolling_std = df_1s['ofi_sum'].rolling(60, min_periods=1).std().fillna(1e-5)
    feat_np[:, 15] = ((df_1s['ofi_sum'] - ofi_rolling_mean) / (ofi_rolling_std + 1e-5)).fillna(0).astype(np.float32)
    
    # 3. Spread Expansion Rate
    feat_np[:, 16] = df_1s['spread_mean'].diff(5).fillna(0).astype(np.float32)
    feat_np[:, 17] = (df_1s['spread_mean'] / (df_1s['spread_mean'].rolling(60, min_periods=1).mean() + 1e-5)).fillna(1.0).astype(np.float32)
    
    # 4. Thermodynamic Shannon Entropy (Order Book Chaos)
    p_bid = (df_1s['bid_vol_sum'] + 1e-5) / (total_vol + 2e-5)
    p_ask = 1.0 - p_bid
    entropy = - (p_bid * np.log2(p_bid + 1e-5) + p_ask * np.log2(p_ask + 1e-5))
    feat_np[:, 18] = entropy.rolling(30, min_periods=1).mean().fillna(0).astype(np.float32)
    
    # 5. Brownian Motion Dispersion (Physics)
    feat_np[:, 19] = (feat_0.rolling(60, min_periods=1).var() / np.sqrt(60)).fillna(0).astype(np.float32)
    
    # 6. Micro-Price Momentum
    feat_np[:, 20] = (df_1s['mid_last'].diff(3).fillna(0) * 100000).astype(np.float32)
    
    # 7. Spread and Returns Mean (Calibration Fill)
    feat_np[:, 21] = df_1s['spread_mean'].rolling(5, min_periods=1).mean().astype(np.float32)
    feat_np[:, 22] = v1_sum.rolling(5, min_periods=1).mean().astype(np.float32)
    
    # ── ADVANCED MATH FORMULAS ──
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

    feat_np[:, 24] = df_1s['ofi_sum'].rolling(5, min_periods=1).sum().fillna(0).astype(np.float32)
    feat_np[:, 25] = df_1s['ofi_sum'].rolling(15, min_periods=1).sum().fillna(0).astype(np.float32)
    feat_np[:, 26] = df_1s['ofi_sum'].rolling(30, min_periods=1).sum().fillna(0).astype(np.float32)
    feat_np[:, 27] = df_1s['ofi_sum'].rolling(60, min_periods=1).sum().fillna(0).astype(np.float32)
    
    bv = pd.Series(np.where(v1_sum > 0, total_vol, np.where(v1_sum < 0, 0, total_vol / 2)), index=df_1s.index)
    sv = total_vol - bv
    feat_np[:, 28] = df_1s['ofi_sum'].astype(np.float32)
    feat_np[:, 29] = (df_1s['ask_vol_sum'] / (df_1s['bid_vol_sum'] + 1e-5)).astype(np.float32)
    
    feat_np[:, 30] = df_1s['dt_var'].rolling(30, min_periods=1).var().fillna(0).astype(np.float32)
    feat_np[:, 31] = (df_1s['spread_mean'] / (total_vol + 1e-5)).rolling(15, min_periods=1).mean().fillna(0).astype(np.float32)
    
    def hurst(s, N):
        rs = (s.rolling(N, min_periods=2).max() - s.rolling(N, min_periods=2).min()) / (s.rolling(N, min_periods=2).std().fillna(1e-5) + 1e-5)
        return np.log(rs + 1e-5) / np.log(N)
    
    feat_np[:, 32] = hurst(df_1s['mid_last'], 100).fillna(0.5).astype(np.float32)
    feat_np[:, 33] = v1_sum.rolling(50, min_periods=1).var().fillna(0).astype(np.float32)
    feat_np[:, 34] = (vol_20 / (vol_20.rolling(100, min_periods=1).mean() + 1e-5)).astype(np.float32)
    feat_np[:, 35] = hurst(df_1s['mid_last'], 50).fillna(0.5).astype(np.float32)
    feat_np[:, 36] = v1_sum.rolling(20, min_periods=1).var().fillna(0).astype(np.float32)
    
    p_vol = (df_1s['bid_vol_sum'] + 1e-2) / (total_vol + 2e-2)
    q_vol = 1.0 - p_vol
    kl_div = p_vol * np.log((p_vol + 1e-8) / (q_vol + 1e-8)) + q_vol * np.log((q_vol + 1e-8) / (p_vol + 1e-8))
    feat_np[:, 37] = kl_div.rolling(15, min_periods=1).mean().fillna(0).astype(np.float32)
    
    p_lead_v = (v1_sum * total_vol.shift(1).fillna(0)).rolling(15, min_periods=1).mean()
    feat_np[:, 38] = p_lead_v.fillna(0).astype(np.float32)
    
    feat_np[:, 39] = (v1_sum * total_vol).rolling(30, min_periods=1).sum().fillna(0).astype(np.float32)
    
    secs = df_1s.index.minute * 60 + df_1s.index.second
    time_to_close = 300 - (secs % 300)
    for h in range(1, 5):
        feat_np[:, 39 + 2*h - 1] = np.sin(time_to_close * (h * 2 * np.pi / 300)).astype(np.float32)
        feat_np[:, 39 + 2*h]     = np.cos(time_to_close * (h * 2 * np.pi / 300)).astype(np.float32)
    feat_np[:, 48] = (df_1s['spread_mean'] / (df_1s['spread_mean'].rolling(100, min_periods=1).mean() + 1e-5)).astype(np.float32)
    feat_np[:, 49] = v1_sum.rolling(500, min_periods=1).std().fillna(0).astype(np.float32)
    feat_np[:, 50] = (v1_sum ** 2).rolling(50, min_periods=1).sum().fillna(0).astype(np.float32)
    
    cum_vol = (df_1s['bid_vol_sum'] + df_1s['ask_vol_sum']).cumsum()
    cum_pv = (df_1s['mid_last'] * (df_1s['bid_vol_sum'] + df_1s['ask_vol_sum'])).cumsum()
    vwap = cum_pv / (cum_vol + 1e-5)
    vwap_std = df_1s['mid_last'].rolling(100, min_periods=1).std().fillna(1e-5)
    feat_np[:, 57] = ((df_1s['mid_last'] - vwap) / (vwap_std + 1e-5)).astype(np.float32)
    
    vol_delta = df_1s['bid_vol_sum'] - df_1s['ask_vol_sum']
    cvd = vol_delta.cumsum()
    feat_np[:, 58] = (df_1s['mid_last'].diff(5).fillna(0) * cvd.diff(5).fillna(0)).astype(np.float32)
    
    sd = (np.sign(v1_sum) == np.sign(v1_sum.shift(1))).astype(np.float32)
    sig_cons = sd.rolling(15, min_periods=1).mean().fillna(0)
    feat_np[:, 59] = (np.log1p(vol_20) * (1.0 - np.abs(sig_cons))).astype(np.float32)
    
    bid_p_approx = df_1s['mid_last'] - (df_1s['spread_mean'] / 200000.0)
    ask_p_approx = df_1s['mid_last'] + (df_1s['spread_mean'] / 200000.0)
    micro_price = (df_1s['ask_vol_sum'] * bid_p_approx + df_1s['bid_vol_sum'] * ask_p_approx) / (df_1s['bid_vol_sum'] + df_1s['ask_vol_sum'] + 1e-5)
    no_vol = (df_1s['bid_vol_sum'] + df_1s['ask_vol_sum']) == 0
    micro_price[no_vol] = df_1s['mid_last'][no_vol]
    feat_np[:, 60] = ((micro_price - df_1s['mid_last']) * 100000).astype(np.float32)
    
    feat_np[:, 61] = (1.0 / (df_1s['dt_var'].rolling(15, min_periods=1).mean().fillna(0) + 1e-5)).astype(np.float32)
    feat_np[:, 62] = df_1s['ofi_sum'].diff(5).fillna(0).astype(np.float32)
    
    long_term_vol = v1_sum.rolling(100, min_periods=1).std().fillna(1e-5)
    feat_np[:, 63] = (vol_20 / (long_term_vol + 1e-5)).astype(np.float32)

    feat_np.flush()
    del v1_sum, total_vol, vol_20, mean_100, std_100, high_100, low_100
    del feat_0, feat_1, feat_2, feat_7, bv, sv, sd; gc.collect()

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
    X_g_windows = np.lib.format.open_memmap(X_g_path, mode='w+', dtype=np.float16, shape=(N, 118, 64))
    X_l_windows = np.lib.format.open_memmap(X_l_path, mode='w+', dtype=np.float16, shape=(N, 15, 64))
    
    batch_size = 2000
    for start_i in range(0, N, batch_size):
        end_i = min(start_i + batch_size, N)
        temp_g = np.empty((end_i - start_i, 118, 64), dtype=np.float16)
        temp_l = np.empty((end_i - start_i, 15, 64), dtype=np.float16)
        for i, idx in enumerate(valid_snaps[start_i:end_i]):
            window_slice = feat_np[idx - SEQ_LEN + 1 : idx + 1]
            window_clean = np.clip(window_slice, -500.0, 500.0)
            window_clean = np.nan_to_num(window_clean, nan=0.0, posinf=500.0, neginf=-500.0)
            
            # Global: Downsample to 118 steps (average of every 5 steps)
            temp_g[i] = window_clean.reshape(118, 5, 64).mean(axis=1).astype(np.float16)
            # Local: Exact raw last 15 ticks
            temp_l[i] = window_clean[-15:, :].astype(np.float16)
            
        X_g_windows[start_i:end_i] = temp_g
        X_l_windows[start_i:end_i] = temp_l
        
    X_g_windows.flush()
    X_l_windows.flush()
    del X_g_windows, X_l_windows, feat_np; gc.collect()

    try: os.remove(temp_feat_path)
    except: pass

    np.savez(meta_path,
             Yr5 = np.array(Yr5_sub, dtype=np.float32),
             T   = np.array(T_sub),
             P   = np.array(P_sub, dtype=np.float32))
    del df_1s; gc.collect()
    return X_g_path, X_l_path, meta_path

# ── TRANSFORMER MODEL WITH POSITION ENCODING ──────────────────────────
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=1000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]

class MicroSniperBlock(nn.Module):
    def __init__(self, input_dim=64, d_local=64, num_heads=2):
        super().__init__()
        self.proj = nn.Linear(input_dim, d_local)
        self.attn = nn.MultiheadAttention(embed_dim=d_local, num_heads=num_heads, batch_first=True)
        self.norm = nn.LayerNorm(d_local)
        self.fc = nn.Sequential(
            nn.Linear(d_local, d_local),
            nn.GELU()
        )
        
    def forward(self, x):
        h = self.proj(x)
        attn_out, _ = self.attn(h, h, h)
        h = self.norm(h + attn_out)
        h = self.fc(h)
        pooled = torch.cat([h.mean(dim=1), h[:, -1, :]], dim=-1)
        return pooled

class MaskedTimeSeriesTransformer(nn.Module):
    def __init__(self, input_dim=64, d_model=128, nhead=4, num_layers=4, dim_feedforward=256, dropout=0.1, num_classes=3, d_local=64):
        super().__init__()
        self.input_projection = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, activation='gelu'
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # MTM Reconstruction Head (Pre-training)
        self.reconstruction_head = nn.Linear(d_model, input_dim)
        
        # Local Micro-Sniper Stream
        self.micro_sniper = MicroSniperBlock(input_dim=input_dim, d_local=d_local)
        
        # Supervised Classification Head (Fine-tuning)
        combined_dim = d_model + (2 * d_local)
        self.classification_head = nn.Sequential(
            nn.Linear(combined_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_classes)
        )
        
    def forward(self, x_global, x_local=None, mask_indices=None, pretrain=False):
        h = self.input_projection(x_global)
        h = self.pos_encoder(h)
        
        if pretrain and mask_indices is not None:
            h = h.masked_fill(mask_indices.unsqueeze(-1), 0.0)
            
        h = self.transformer_encoder(h)
        
        if pretrain:
            return self.reconstruction_head(h)
        else:
            pooled_global = h.mean(dim=1)
            
            if x_local is None:
                pooled_local = torch.zeros(x_global.size(0), 128, device=x_global.device)
            else:
                pooled_local = self.micro_sniper(x_local)
                
            combined = torch.cat([pooled_global, pooled_local], dim=1)
            logits = self.classification_head(combined)
            return combined, logits

class HFTDataset(torch.utils.data.Dataset):
    def __init__(self, X_global, X_local, Y, mean_g, std_g, mean_l, std_l):
        self.X_global = X_global
        self.X_local = X_local
        self.Y = Y
        self.mean_g = torch.tensor(mean_g, dtype=torch.float32)
        self.std_g = torch.tensor(std_g, dtype=torch.float32)
        self.mean_l = torch.tensor(mean_l, dtype=torch.float32)
        self.std_l = torch.tensor(std_l, dtype=torch.float32)
        
    def __len__(self):
        return len(self.X_global)
        
    def __getitem__(self, idx):
        x_g = torch.tensor(self.X_global[idx], dtype=torch.float32)
        x_g = (x_g - self.mean_g) / self.std_g
        
        x_l = torch.tensor(self.X_local[idx], dtype=torch.float32)
        x_l = (x_l - self.mean_l) / self.std_l
        
        if self.Y is not None:
            return x_g, x_l, self.Y[idx]
        return x_g, x_l

# ── PIPELINE RUNNER ───────────────────────────────────────────────
def run_bert_pretrain_pipeline():
    global CACHE_DIR
    set_seed(SEED)
    print("🧠 BERT-STYLE MASKED TIME-SERIES PRE-TRAINING PIPELINE", flush=True)
    print(f"   Device: {DEVICE.upper()}\n", flush=True)
    
    required_bases = ['EURUSD_V3_PART_1', 'EURUSD_V3_PART_2', 'EURUSD_V3_PART_3', 'EURUSD_V3_PART_4', 'EURUSD_V3_PART_5']
    
    cache_found = True
    for base in required_bases:
        X_g_path = os.path.join(CACHE_DIR, f"X_global_{base}.npy")
        X_l_path = os.path.join(CACHE_DIR, f"X_local_{base}.npy")
        meta_path = os.path.join(CACHE_DIR, f"meta_{base}.npz")
        if not os.path.exists(X_g_path) or not os.path.exists(X_l_path) or not os.path.exists(meta_path):
            cache_found = False
            break
            
    if not cache_found:
        print(f"ℹ️ Cache files not found in '{CACHE_DIR}'. Scanning '/kaggle/input'...", flush=True)
        possible_dirs = []
        for root, _, files in os.walk('/kaggle/input'):
            has_all = True
            for base in required_bases:
                if f"X_global_{base}.npy" not in files or f"meta_{base}.npz" not in files:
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
    cache_files = sorted(glob.glob(os.path.join(CACHE_DIR, "X_global_EURUSD_V3_PART_*.npy")))
    bases = [os.path.basename(f)[9:-4] for f in cache_files]
    
    if len(bases) == 1:
        base = bases[0]
        meta = np.load(os.path.join(CACHE_DIR, f"meta_{base}.npz"), allow_pickle=True)
        targets_cont = meta['Yr5']
        targets_cls = pips_to_class(targets_cont)
        times = meta['T']
        X_ds_mmap = np.load(os.path.join(CACHE_DIR, f"X_global_{base}.npy"), mmap_mode='r')
        X_loc_mmap = np.load(os.path.join(CACHE_DIR, f"X_local_{base}.npy"), mmap_mode='r')
        N = X_ds_mmap.shape[0]
        
        X_ds = np.array(X_ds_mmap, dtype=np.float16)
        X_local = np.array(X_loc_mmap, dtype=np.float16)
            
        split_idx = int(N * 0.8)
        X_train = X_ds[:split_idx]; X_train_local = X_local[:split_idx]; Y_train_cls = targets_cls[:split_idx]; Y_train_cont = targets_cont[:split_idx]
        X_val_ds = X_ds[split_idx:]; X_val_local = X_local[split_idx:]; Yg5_val_cls = targets_cls[split_idx:]; Yr5_val_cont = targets_cont[split_idx:]; T_val = times[split_idx:]
    else:
        train_bases = bases[:-1]; val_base = bases[-1]
        print(f"ℹ️ Training parts: {train_bases} | Val part: {val_base}", flush=True)
        
        X_train_list, X_train_local_list, Y_train_list, Y_train_cont_list = [], [], [], []
        chunk_size = 5000
        for base in train_bases:
            meta = np.load(os.path.join(CACHE_DIR, f"meta_{base}.npz"), allow_pickle=True)
            targets_cont = meta['Yr5']
            targets_cls = pips_to_class(targets_cont)
            X_ds_mmap = np.load(os.path.join(CACHE_DIR, f"X_global_{base}.npy"), mmap_mode='r')
            X_loc_mmap = np.load(os.path.join(CACHE_DIR, f"X_local_{base}.npy"), mmap_mode='r')
            X_train_list.append(np.array(X_ds_mmap, dtype=np.float16))
            X_train_local_list.append(np.array(X_loc_mmap, dtype=np.float16))
            Y_train_list.append(targets_cls); Y_train_cont_list.append(targets_cont)
            
        X_train = np.concatenate(X_train_list, axis=0)
        X_train_local = np.concatenate(X_train_local_list, axis=0)
        Y_train_cls = np.concatenate(Y_train_list, axis=0)
        Y_train_cont = np.concatenate(Y_train_cont_list, axis=0)
        
        meta_val = np.load(os.path.join(CACHE_DIR, f"meta_{val_base}.npz"), allow_pickle=True)
        Yr5_val_cont = meta_val['Yr5']; Yg5_val_cls = pips_to_class(Yr5_val_cont); T_val = meta_val['T']
        X_val_ds_mmap = np.load(os.path.join(CACHE_DIR, f"X_global_{val_base}.npy"), mmap_mode='r')
        X_val_loc_mmap = np.load(os.path.join(CACHE_DIR, f"X_local_{val_base}.npy"), mmap_mode='r')
        X_val_ds = np.array(X_val_ds_mmap, dtype=np.float16)
        X_val_local = np.array(X_val_loc_mmap, dtype=np.float16)

    print("   📊 Calculating statistics...", flush=True)
    X_mean = X_train.mean(axis=(0, 1), dtype=np.float32)
    X_std  = X_train.std(axis=(0, 1), dtype=np.float32) + 1e-5
    X_local_mean = X_train_local.mean(axis=(0, 1), dtype=np.float32)
    X_local_std  = X_train_local.std(axis=(0, 1), dtype=np.float32) + 1e-5

    # Small manual scale for validation set to keep it in VRAM
    tensor_X_val = torch.tensor(((X_val_ds.astype(np.float32) - X_mean) / X_std), dtype=torch.float32).to(DEVICE)
    tensor_X_val_local = torch.tensor(((X_val_local.astype(np.float32) - X_local_mean) / X_local_std), dtype=torch.float32).to(DEVICE)
    del X_val_ds, X_val_local; gc.collect()
    
    # ── PHASE 1: SELF-SUPERVISED PRE-TRAINING (MTM) ──────────────────
    print("\n🔥 PHASE 1: BERT-style Masked Pre-training (MTM)...", flush=True)
    model = MaskedTimeSeriesTransformer(input_dim=64).to(DEVICE)
    optimizer_pt = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    
    pretrain_dataset = HFTDataset(X_train, X_train_local, None, X_mean, X_std, X_local_mean, X_local_std)
    pretrain_loader = DataLoader(pretrain_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    
    for epoch in range(1, PRETRAIN_EPOCHS + 1):
        model.train()
        total_pt_loss = 0.0
        for batch in pretrain_loader:
            x_batch = batch[0].to(DEVICE)
            optimizer_pt.zero_grad()
            
            # Mask 15% of the steps randomly
            rand = torch.rand(x_batch.size(0), x_batch.size(1), device=DEVICE)
            mask_indices = rand < 0.15
            
            reconstructed_x = model(x_batch, mask_indices=mask_indices, pretrain=True)
            
            mask_expanded = mask_indices.unsqueeze(-1).expand_as(x_batch)
            loss = nn.functional.mse_loss(reconstructed_x[mask_expanded], x_batch[mask_expanded], reduction='mean')
            
            loss.backward()
            optimizer_pt.step()
            total_pt_loss += loss.item()
            
        print(f"   Pre-train Epoch {epoch}/{PRETRAIN_EPOCHS} | Reconstruction MSE Loss: {total_pt_loss/len(pretrain_loader):.6f}", flush=True)
        
    # Free memory
    del pretrain_loader, pretrain_dataset
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        
    # ── PHASE 2: SUPERVISED FINE-TUNING ──────────────────────────────
    print("\n🔥 PHASE 2: Supervised Fine-Tuning on 3-Class Return Labels (DUMP/FLAT/PUMP)...", flush=True)
    finetune_dataset = HFTDataset(X_train, X_train_local, Y_train_cls, X_mean, X_std, X_local_mean, X_local_std)
    finetune_loader = DataLoader(finetune_dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    
    classes_count = np.bincount(Y_train_cls, minlength=3)
    class_weights = len(Y_train_cls) / (3.0 * (classes_count + 1e-5))
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    
    optimizer_ft = optim.AdamW(model.parameters(), lr=LEARNING_RATE * 0.1, weight_decay=1e-2)
    scheduler_ft = optim.lr_scheduler.CosineAnnealingLR(optimizer_ft, T_max=FINETUNE_EPOCHS)
    
    
    best_val_acc = 0.0
    for epoch in range(1, FINETUNE_EPOCHS + 1):
        model.train()
        total_ft_loss = 0.0
        for bx_glob, bx_loc, by in finetune_loader:
            bx_glob, bx_loc, by = bx_glob.to(DEVICE), bx_loc.to(DEVICE), by.to(DEVICE)
            optimizer_ft.zero_grad()
            _, logits = model(bx_glob, x_local=bx_loc)
            loss = criterion(logits, by)
            loss.backward()
            optimizer_ft.step()
            total_ft_loss += loss.item()
        scheduler_ft.step()
        
        # Validation checks
        model.eval()
        with torch.no_grad():
            _, val_logits = model(tensor_X_val, x_local=tensor_X_val_local)
            val_preds = torch.argmax(val_logits, dim=1).cpu().numpy()
            
            # Target active trades win rate (excluding Flat class 1)
            val_prob = torch.softmax(val_logits, dim=1).cpu().numpy()
            prob_down = val_prob[:, 0]
            prob_flat = val_prob[:, 1]
            prob_up   = val_prob[:, 2]
            
            dir_conf = np.zeros_like(prob_up)
            for idx in range(len(val_preds)):
                pred = val_preds[idx]
                if pred == 2:
                    dir_conf[idx] = prob_up[idx]
                elif pred == 0:
                    dir_conf[idx] = prob_down[idx]
                else:
                    dir_conf[idx] = prob_flat[idx]
                    
            mask_active = (dir_conf >= 0.70) & (val_preds != 1)
            if mask_active.sum() > 0:
                acc_dir = (np.sign(val_preds[mask_active]-1) == np.sign(Yg5_val_cls[mask_active]-1)).sum() / mask_active.sum() * 100
            else:
                acc_dir = 0.0
                
            print(f"   Epoch {epoch}/{FINETUNE_EPOCHS} | Loss: {total_ft_loss/len(finetune_loader):.4f} | Unseen Active Win Rate (>=70% Conf): {acc_dir:.2f}%", flush=True)
            if acc_dir > best_val_acc:
                best_val_acc = acc_dir
                torch.save(model.state_dict(), 'best_bert_transformer_finetuned.pth')

    # ── PHASE 3: FINAL EVALUATION SUITE ──────────────────────────────
    import pandas as pd
    print("\n🔥 PHASE 3: Generating Foundational BERT-Transformer Report...", flush=True)
    if os.path.exists('best_bert_transformer_finetuned.pth'):
        model.load_state_dict(torch.load('best_bert_transformer_finetuned.pth'))
    model.eval()
    
    with torch.no_grad():
        # Get Joint Embeddings for Isolation Forest News Shield
        train_emb_list = []
        for s_i in range(0, len(X_train), 2000):
            e_i = min(s_i + 2000, len(X_train))
            bx_g = torch.tensor((X_train[s_i:e_i].astype(np.float32) - X_mean) / X_std, dtype=torch.float32).to(DEVICE)
            bx_l = torch.tensor((X_train_local[s_i:e_i].astype(np.float32) - X_local_mean) / X_local_std, dtype=torch.float32).to(DEVICE)
            emb_chunk, _ = model(bx_g, x_local=bx_l)
            train_emb_list.append(emb_chunk.cpu().numpy())
        train_embs = np.concatenate(train_emb_list, axis=0)
        
        val_embs, val_logits = model(tensor_X_val, x_local=tensor_X_val_local)
        val_embs = val_embs.cpu().numpy()
        val_prob = torch.softmax(val_logits, dim=1).cpu().numpy()
        
    # Fit Anomaly Shield on Fine-tuned Embeddings
    print("\n🛡️ Training Expert 3: The Anomaly News Shield (Isolation Forest)...", flush=True)
    subset_indices = np.random.choice(len(train_embs), size=min(30000, len(train_embs)), replace=False)
    shield = IsolationForest(n_estimators=100, max_samples='auto', contamination=0.10, random_state=SEED, n_jobs=-1)
    shield.fit(train_embs[subset_indices])
    val_anomaly_flags = shield.predict(val_embs)
    normal_pct = (val_anomaly_flags == 1).sum() / len(val_anomaly_flags) * 100
    print(f"   🛡️ News Shield initialized. Outlier Filter Rate: {100 - normal_pct:.2f}% (Skipping volatile periods)", flush=True)

    preds_val = np.argmax(val_prob, axis=1)
    prob_down_val = val_prob[:, 0]
    prob_up_val   = val_prob[:, 2]
    dir_conf_val  = np.zeros_like(prob_up_val)
    for idx in range(len(preds_val)):
        pred = preds_val[idx]
        if pred == 2:
            dir_conf_val[idx] = prob_up_val[idx]
        elif pred == 0:
            dir_conf_val[idx] = prob_down_val[idx]
        else:
            dir_conf_val[idx] = val_prob[idx, 1]

    report_lines = []
    report_lines.append("\n=======================================================")
    report_lines.append("🧠 FOUNDATIONAL BERT-TRANSFORMER FOREX REPORT")
    report_lines.append("=======================================================")
    
    report_lines.append("\n⚡ MULTI-MODEL PANEL RESULTS (ALL PREDICTIONS - INCLUDING FLAT):")
    report_lines.append(f"   {'Min Confidence':<15} | {'Signals Count':<14} | {'Direction Acc':<15} | {'Group Acc':<10}")
    report_lines.append(f"   {'─'*65}")
    for thresh in [0.0, 0.50, 0.60, 0.70, 0.80, 0.85]:
        mask = (dir_conf_val >= thresh)
        count = mask.sum()
        if count == 0: continue
        acc_dir = (np.sign(preds_val[mask]-1) == np.sign(Yg5_val_cls[mask]-1)).sum() / count * 100
        acc_grp = accuracy_score(Yg5_val_cls[mask], preds_val[mask]) * 100
        report_lines.append(f"   {thresh*100:5.1f}%          | {count:6d} / {len(preds_val)} | {acc_dir:12.2f}% | {acc_grp:9.2f}%")
    report_lines.append(f"   {'─'*65}\n")

    report_lines.append("🔥 ACTIVE TRADE SIGNALS ONLY (EXCLUDING FLAT PREDICTIONS):")
    report_lines.append(f"   {'Min Confidence':<15} | {'Active Trades':<14} | {'Direction Acc':<15} | {'Group Acc':<10}")
    report_lines.append(f"   {'─'*65}")
    for thresh in [0.0, 0.50, 0.60, 0.70, 0.80, 0.85]:
        mask = (dir_conf_val >= thresh) & (preds_val != 1)
        count = mask.sum()
        if count == 0: continue
        acc_dir = (np.sign(preds_val[mask]-1) == np.sign(Yg5_val_cls[mask]-1)).sum() / count * 100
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
        acc_dir = (np.sign(preds_val[mask]-1) == np.sign(Yg5_val_cls[mask]-1)).sum() / count * 100
        acc_grp = accuracy_score(Yg5_val_cls[mask], preds_val[mask]) * 100
        report_lines.append(f"   {thresh*100:5.1f}%          | {count:6d} / {len(preds_val)} | {acc_dir:12.2f}% | {acc_grp:9.2f}%")
    report_lines.append(f"   {'─'*65}\n")

    report_lines.append("🛡️ SAFE MODE: ACTIVE TRADE SIGNALS ONLY (EXCLUDING FLAT PREDICTIONS):")
    report_lines.append(f"   {'Min Confidence':<15} | {'Active Trades':<14} | {'Direction Acc':<15} | {'Group Acc':<10}")
    report_lines.append(f"   {'─'*65}")
    for thresh in [0.0, 0.50, 0.60, 0.70, 0.80, 0.85]:
        mask = (dir_conf_val >= thresh) & (preds_val != 1) & clean_mask
        count = mask.sum()
        if count == 0: continue
        acc_dir = (np.sign(preds_val[mask]-1) == np.sign(Yg5_val_cls[mask]-1)).sum() / count * 100
        acc_grp = accuracy_score(Yg5_val_cls[mask], preds_val[mask]) * 100
        report_lines.append(f"   {thresh*100:5.1f}%          | {count:6d} / {len(preds_val)} | {acc_dir:12.2f}% | {acc_grp:9.2f}%")
    report_lines.append(f"   {'─'*65}\n")

    # ── SESSION-WISE MARKET DYNAMICS REPORT ──
    try:
        dt_index = pd.to_datetime(T_val)
        hours_gmt = dt_index.hour
        london_mask = (hours_gmt >= 8) & (hours_gmt < 16)
        ny_mask = (hours_gmt >= 13) & (hours_gmt < 21)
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
            acc_dir = (np.sign(preds_val[mask]-1) == np.sign(Yg5_val_cls[mask]-1)).sum() / count * 100
            avg_conf = np.mean(dir_conf_val[mask]) * 100
            report_lines.append(f"   {name:<20} | {count:6d} / {sess_mask.sum():5d} | {acc_dir:13.2f}% | {avg_conf:12.1f}%")
        report_lines.append(f"   {'─'*71}\n")
    except Exception as e:
        report_lines.append(f"⚠️ Could not generate Session-wise Performance Report: {e}\n")

    # ── FINAL PROOF TABLE ──
    report_lines.append("\n   🔍 PROOF TABLE — Last 15 Consecutive Candles in Validation Data (Unseen Data):")
    report_lines.append(f"   {'Time':<22} | {'Real Pips':>10} | {'Real Group':<22} | {'AI Group [Conf %]':<28} | R")
    report_lines.append(f"   {'─'*112}")
    start_idx_val = max(0, len(preds_val) - 15)
    for idx in range(start_idx_val, len(preds_val)):
        ok = '✅' if np.sign(preds_val[idx]-1)==np.sign(Yg5_val_cls[idx]-1) else '❌'
        ai_label_conf = f"{class_to_label(preds_val[idx])} [{dir_conf_val[idx]*100:.1f}%]"
        report_lines.append(f"   {str(T_val[idx])[:19]:<22} | {Yr5_val_cont[idx]:>+10.2f}p | {class_to_label(Yg5_val_cls[idx]):<22} | {ai_label_conf:<28} | {ok}")
    report_lines.append(f"   {'─'*112}\n")

    report_content = "\n".join(report_lines)
    print(report_content, flush=True)

    # Save summary report
    with open('ensemble_panel_report.txt', 'w', encoding='utf-8') as f:
        f.write(report_content)
    print("📝 Saved summary report to ensemble_panel_report.txt", flush=True)

    # Save ALL validation candles to validation_proof_table_all.txt
    txt_out = 'validation_proof_table_all.txt'
    with open(txt_out, 'w', encoding='utf-8') as f:
        f.write(f"🔍 PROOF TABLE — All {len(preds_val):,} Consecutive Candles in Validation Data (Unseen Data):\n")
        f.write(f"{'Time':<22} | {'Real Pips':>10} | {'Real Group':<22} | {'AI Group [Conf %]':<28} | R\n")
        f.write("─"*112 + "\n")
        for idx in range(len(preds_val)):
            ok = '✅' if np.sign(preds_val[idx]-1)==np.sign(Yg5_val_cls[idx]-1) else '❌'
            ai_label_conf = f"{class_to_label(preds_val[idx])} [{dir_conf_val[idx]*100:.1f}%]"
            f.write(f"{str(T_val[idx])[:19]:<22} | {Yr5_val_cont[idx]:>+10.2f}p | {class_to_label(Yg5_val_cls[idx]):<22} | {ai_label_conf:<28} | {ok}\n")
    print(f"📊 Saved complete proof table of all {len(preds_val):,} candles to {txt_out}", flush=True)

    # ── GENERATE ERROR ANALYSIS CSV FOR META-LEARNER (THE JUDGE) ──
    csv_out = 'model1_error_analysis.csv'
    is_correct = (np.sign(preds_val-1) == np.sign(Yg5_val_cls-1)).astype(int)
    
    import pandas as pd
    df_err = pd.DataFrame({
        'Time': T_val,
        'True_Target_Pips': Yr5_val_cont,
        'True_Class': Yg5_val_cls,
        'Model_Prediction_Class': preds_val,
        'Model_Confidence': dir_conf_val,
        'Is_Correct': is_correct,
        'Anomaly_Flag': val_anomaly_flags
    })
    df_err.to_csv(csv_out, index=False)
    print(f"🤖 Saved raw predictions data for Corrector AI (Meta-Learner) training to {csv_out}", flush=True)

    # ── PHASE 4: THE META-LEARNER (CORRECTOR AI) ──
    print("\n🔥 PHASE 4: Training & Evaluating The Meta-Learner (Corrector AI)...", flush=True)
    from sklearn.ensemble import RandomForestClassifier
    
    split_idx = int(len(preds_val) * 0.5)
    
    # Features for Corrector AI: Embeddings + Model 1 Probabilities
    X_corr_features = np.concatenate([val_embs, val_prob], axis=1)
    
    # Train Corrector to predict if Model 1 is correct (1) or wrong (0)
    X_corr_train = X_corr_features[:split_idx]
    y_corr_train = is_correct[:split_idx]
    X_corr_test = X_corr_features[split_idx:]
    y_corr_test = is_correct[split_idx:]
    
    # Train Corrector AI
    corrector = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=SEED, n_jobs=-1, class_weight='balanced')
    corrector.fit(X_corr_train, y_corr_train)
    
    # Predict on Val-B
    corr_prob = corrector.predict_proba(X_corr_test)[:, 1] # Probability of being correct
    
    # Evaluate combined system on Val-B
    preds_val_b = preds_val[split_idx:]
    Yg5_val_cls_b = Yg5_val_cls[split_idx:]
    dir_conf_val_b = dir_conf_val[split_idx:]
    anomaly_flags_b = val_anomaly_flags[split_idx:]
    
    print("\n=======================================================", flush=True)
    print("🤖 THE META-LEARNER (CORRECTOR) FINAL REPORT ON VAL-B", flush=True)
    print("=======================================================", flush=True)
    
    for thresh in [0.0, 0.50, 0.60, 0.70, 0.80]:
        print(f"\n⚡ BASE MODEL 1 (>= {thresh*100:.0f}% Confidence) [Before Corrector]:", flush=True)
        mask_base = (dir_conf_val_b >= thresh) & (preds_val_b != 1) & (anomaly_flags_b == 1)
        count_base = mask_base.sum()
        if count_base > 0:
            acc_base = (np.sign(preds_val_b[mask_base]-1) == np.sign(Yg5_val_cls_b[mask_base]-1)).sum() / count_base * 100
            print(f"   Active Trades: {count_base:4d} | Direction Acc: {acc_base:.2f}%", flush=True)
        else:
            print(f"   Active Trades: {count_base:4d} | Direction Acc: N/A", flush=True)
            
        print(f"🛡️ SUPER AI (Base Model + Corrector AI > 50% Confidence):", flush=True)
        # Corrector Filter: We only keep trades where Corrector AI thinks it is >50% likely to be CORRECT
        mask_super = mask_base & (corr_prob > 0.50)
        count_super = mask_super.sum()
        if count_super > 0:
            acc_super = (np.sign(preds_val_b[mask_super]-1) == np.sign(Yg5_val_cls_b[mask_super]-1)).sum() / count_super * 100
            print(f"   Active Trades: {count_super:4d} | Direction Acc: {acc_super:.2f}% (Saved {count_base - count_super} risky trades!)", flush=True)
        else:
            print(f"   Active Trades: {count_super:4d} | Direction Acc: N/A", flush=True)
            
    print("\n✅ Training and Evaluation Pipeline Complete!", flush=True)

if __name__ == '__main__':
    run_bert_pretrain_pipeline()
