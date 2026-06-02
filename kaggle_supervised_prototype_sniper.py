import numpy as np
import os, time, gc
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.cluster import MiniBatchKMeans
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# ── CONFIG ───────────────────────────────────────────────────────
CACHE_DIR            = '/kaggle/working/feat_cache' if os.path.exists('/kaggle/working') else './feat_cache'
DASHBOARD_PATH       = '/kaggle/working/supervised_prototype_dashboard.png' if os.path.exists('/kaggle/working') else './supervised_prototype_dashboard.png'
K_CLUSTERS           = 10000  # Number of prototype templates
BATCH_SIZE           = 1024  # Large batch size for speed and stability
EPOCHS               = 100000
LEARNING_RATE        = 0.002
FLAT_THRESHOLD       = 0.38
SEQ_LEN              = 295   # Tick window sequence length
CHECKPOINT_FILE      = 'supervised_prototype_checkpoint.pth'
BEST_CHECKPOINT_FILE = 'best_val_prototype_checkpoint.pth'
FORCE_RECLUSTER      = True  # Force re-running class-conditional clustering and ignore old checkpoints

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

# ── PYTORCH DATASET ───────────────────────────────────────────────
class PrototypeDataset(torch.utils.data.Dataset):
    def __init__(self, X_ds, Y_cls, Y_cont):
        self.X      = torch.tensor(X_ds, dtype=torch.float32)
        self.Y_cls  = torch.tensor(Y_cls, dtype=torch.long)
        self.Y_cont = torch.tensor(Y_cont, dtype=torch.float32)
        
    def __len__(self):
        return len(self.Y_cls)
        
    def __getitem__(self, idx):
        return self.X[idx], self.Y_cls[idx], self.Y_cont[idx]

# ── DIRECTION AWARE CUSTOM LOSS ────────────────────────────────────
class DirectionAwareLoss(nn.Module):
    def __init__(self, label_smoothing=0.15, alpha=0.01, beta=0.2):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.alpha = alpha  # Weight for continuous regression (MSE)
        self.beta = beta    # Weight for direction sign mismatch
        
        pip_vals = [class_to_pip_val(c) for c in range(31)]
        self.register_buffer('pip_vals', torch.tensor(pip_vals, dtype=torch.float32))

    def forward(self, logits, targets_cls, targets_cont):
        loss_ce = self.ce(logits, targets_cls)
        
        probs = torch.softmax(logits, dim=1)
        expected_pips = torch.sum(probs * self.pip_vals, dim=1)
        
        targets_cont = torch.nan_to_num(targets_cont, nan=0.0, posinf=500.0, neginf=-500.0)
        loss_reg = torch.mean((expected_pips - targets_cont) ** 2)
        
        loss_dir = torch.mean(torch.relu(-expected_pips * targets_cont))
        
        return loss_ce + self.alpha * loss_reg + self.beta * loss_dir

# ── PYTORCH SUPERVISED PROTOTYPE NETWORK ─────────────────────────
class SupervisedPrototypeSniper(nn.Module):
    def __init__(self, K=K_CLUSTERS, input_dim=570, num_classes=31, init_centers=None, init_logits=None):
        super().__init__()
        if init_centers is not None:
            self.prototypes = nn.Parameter(torch.tensor(init_centers, dtype=torch.float32), requires_grad=True)
        else:
            self.prototypes = nn.Parameter(torch.randn(K, input_dim, dtype=torch.float32), requires_grad=True)
            
        if init_logits is not None:
            self.lookup_logits = nn.Parameter(torch.tensor(init_logits, dtype=torch.float32), requires_grad=True)
        else:
            self.lookup_logits = nn.Parameter(torch.zeros(K, num_classes, dtype=torch.float32), requires_grad=True)
            
        # Trainable temperature scaling the softmin distances
        self.temperature = nn.Parameter(torch.tensor([3.0], dtype=torch.float32), requires_grad=True)

    def forward(self, x):
        # Compute pairwise Euclidean distance between inputs x and prototypes
        dists = torch.cdist(x, self.prototypes)
        
        # Softmin mapping: shorter distance = larger weight.
        min_dists, _ = torch.min(dists, dim=1, keepdim=True)
        scaled_dists = -(dists - min_dists) * self.temperature
        
        weights = torch.softmax(scaled_dists, dim=1) # [B, K]
        
        # Differentiable soft class mapping via softmax over learnable lookup_logits
        class_probs = torch.softmax(self.lookup_logits, dim=1) # [K, 31]
        
        probs = torch.matmul(weights, class_probs) # [B, 31]
        logits = torch.log(probs + 1e-7)
        return logits

# ── FREQUENCY NORMALIZED PREDICTION ──────────────────────────────
def predict_with_frequency_normalization(probs, class_freqs, flat_threshold=FLAT_THRESHOLD, use_normalization=False):
    if use_normalization:
        norm_probs = probs / (class_freqs + 1e-6)
    else:
        norm_probs = probs
    
    p_dump = probs[:, :15].sum(axis=1)
    p_flat = probs[:, 15]
    p_pump = probs[:, 16:].sum(axis=1)
    
    preds = np.zeros(len(probs), dtype=np.int64)
    confs = np.zeros(len(probs), dtype=np.float32)
    
    for idx in range(len(probs)):
        prob_flat = p_flat[idx]
        prob_dump = p_dump[idx]
        prob_pump = p_pump[idx]
        
        if prob_flat >= flat_threshold:
            preds[idx] = 15
            confs[idx] = prob_flat
        elif prob_pump > prob_dump:
            best_pump_sub = np.argmax(norm_probs[idx, 16:])
            preds[idx] = 16 + best_pump_sub
            confs[idx] = prob_pump
        else:
            best_dump_sub = np.argmax(norm_probs[idx, :15])
            preds[idx] = best_dump_sub
            confs[idx] = prob_dump
            
    return preds, confs

# ── VISUAL DASHBOARD ──────────────────────────────────────────────
def save_visual_dashboard(tick_matrix, actual_body, predicted_body, predicted_prob, timestamp, epoch):
    try:
        plt.style.use('dark_background')
        fig = plt.figure(figsize=(14, 7), facecolor='#0D0E15')
        
        ax_flow = plt.subplot2grid((1,3),(0,0),colspan=2,fig=fig,facecolor='#12131F')
        ax_flow.set_title(f"295s Market Physics ({timestamp})", color='#E0E6ED', fontsize=12, fontweight='bold')
        s = np.arange(len(tick_matrix))
        ax_flow.plot(s, tick_matrix[:,0], color='#00F0FF', label='Velocity', alpha=0.8, linewidth=1.5)
        ax_flow.set_ylabel('Velocity (Pips)', color='#00F0FF'); ax_flow.tick_params(colors='#8892B0')
        ax_flow.grid(True, color='#1F2335', linestyle='--', alpha=0.5)
        
        ax2 = ax_flow.twinx()
        ax2.plot(s, tick_matrix[:,52], color='#FF9E3B', alpha=0.5, label='Pressure', linestyle=':')
        ax2.set_ylabel('Pressure', color='#FF9E3B'); ax2.tick_params(colors='#8892B0')
        
        lines,labs = ax_flow.get_legend_handles_labels()
        lines2,labs2 = ax2.get_legend_handles_labels()
        ax_flow.legend(lines+lines2, labs+labs2, loc='upper left', facecolor='#1A1B26', edgecolor='#292E42')
        
        ax_ui = plt.subplot2grid((1,3),(0,2),fig=fig,facecolor='#12131F')
        ax_ui.set_title(f"Prototype Forecast (Epoch {epoch})", color='#E0E6ED', fontsize=12, fontweight='bold')
        ax_ui.set_xlim(-1,2); ax_ui.set_ylim(-30,30)
        ax_ui.axhline(0, color='#292E42', linewidth=1); ax_ui.tick_params(colors='#8892B0')
        
        pc = '#FF2A5F' if predicted_body < 0 else '#00FF88'
        ax_ui.add_patch(patches.Rectangle((-0.25,min(0,predicted_body)),0.5,max(abs(predicted_body),0.5),color=pc,alpha=0.9))
        lbl = f"Forecast\n{predicted_body:+.1f}p\n({predicted_prob*100:.1f}%)"
        ax_ui.text(0, predicted_body+(3 if predicted_body>=0 else -6), lbl, color=pc, ha='center', fontweight='bold', fontsize=10)
        
        rc = '#FF2A5F' if actual_body < 0 else '#00FF88'
        ax_ui.add_patch(patches.Rectangle((0.75,min(0,actual_body)),0.5,max(abs(actual_body),0.5),color=rc,alpha=0.9))
        ax_ui.text(1, actual_body+(3 if actual_body>=0 else -6), f"Actual\n{actual_body:+.1f}p", color=rc, ha='center', fontweight='bold', fontsize=10)
        
        ax_ui.set_xticks([0,1])
        ax_ui.set_xticklabels(['PREDICTED','ACTUAL'], color='#E0E6ED', fontweight='bold')
        ax_ui.grid(True, color='#1F2335', linestyle=':', alpha=0.5)
        
        plt.tight_layout()
        plt.savefig(DASHBOARD_PATH, dpi=120, facecolor=fig.get_facecolor(), edgecolor='none')
        plt.close()
        print("   📸 Dashboard saved!", flush=True)
    except Exception as e:
        print(f"   ⚠️ Dashboard error: {e}", flush=True)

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

# ── MAIN PIPELINE ─────────────────────────────────────────────────
def run_supervised_prototype_matching():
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
            
    print("🔱 SUPERVISED PROTOTYPE SNIPER | ERROR-DRIVEN TEMPLATE TRAINING", flush=True)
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
    
    # ── 1. Load and Downsample Training Data ──────────────────────
    print("⏳ Loading & Downsampling Training data (RAM-Safe)...", flush=True)
    X_train_list, Y_train_list, Y_train_cont_list = [], [], []
    
    for base in train_bases:
        X_path = os.path.join(CACHE_DIR, f"X_{base}.npy")
        meta_path = os.path.join(CACHE_DIR, f"meta_{base}.npz")
        
        if os.path.exists(X_path) and os.path.exists(meta_path):
            print(f"   📖 Processing: {base}", flush=True)
            meta = np.load(meta_path, allow_pickle=True)
            targets_cont = meta['Yr5']
            targets_cls = pips_to_class(targets_cont)
            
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
            gc.collect()

    if not X_train_list:
        print("❌ No training cache files found!", flush=True)
        return
        
    X_train      = np.concatenate(X_train_list, axis=0)
    Y_train_cls  = np.concatenate(Y_train_list, axis=0)
    Y_train_cont = np.concatenate(Y_train_cont_list, axis=0)
    print(f"✅ Loaded {X_train.shape[0]:,} training windows. Shape: {X_train.shape}", flush=True)
    
    # Scale features using training mean/std to stabilize Euclidean distances
    print("⏳ Scaling features (Z-Score Normalization)...", flush=True)
    X_mean = X_train.mean(axis=0, keepdims=True)
    X_std  = X_train.std(axis=0, keepdims=True) + 1e-5
    X_train = (X_train - X_mean) / X_std
    
    # Calculate overall class frequencies (base rates) in training dataset
    class_counts = np.bincount(Y_train_cls, minlength=31)
    class_freqs  = class_counts / (class_counts.sum() + 1e-6)
    
    # ── 2. Load and Downsample Validation Data ────────────────────
    print(f"\n⏳ Loading & Downsampling Validation data: {val_base}...", flush=True)
    val_X_path = os.path.join(CACHE_DIR, f"X_{val_base}.npy")
    val_meta_path = os.path.join(CACHE_DIR, f"meta_{val_base}.npz")
    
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
        
    X_val_ds = (X_val_ds - X_mean) / X_std
    val_dataset = PrototypeDataset(X_val_ds, Yg5_val_cls, Yr5_val_cont)
    val_loader  = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    print(f"✅ Loaded {N_val:,} validation windows. Shape: {X_val_ds.shape}", flush=True)
    
    # ── 3. Initialize Model Parameters (KMeans/Checkpoint) ──────────
    model = None
    
    if os.path.exists(CHECKPOINT_FILE) and not FORCE_RECLUSTER:
        print(f"\n📂 Checkpoint found: '{CHECKPOINT_FILE}'. Loading model...", flush=True)
        model = SupervisedPrototypeSniper(K=K_CLUSTERS, input_dim=570, num_classes=31)
        model.load_state_dict(torch.load(CHECKPOINT_FILE, map_location=device))
        model = model.to(device)
    else:
        print(f"\n🔮 No checkpoint. Clustering market states into {K_CLUSTERS} centers...", flush=True)
        # Class-specific KMeans logic:
        # 1. Distribute the 1000 clusters among the 31 classes dynamically
        total_prototypes = K_CLUSTERS
        num_classes = 31
        min_k_per_class = 8  # Ensure rare active classes get at least some prototype templates
        
        # Count samples per class in training data
        class_counts = np.bincount(Y_train_cls, minlength=num_classes)
        print("   📊 Class frequencies in training data:", flush=True)
        for c in range(num_classes):
            print(f"      Class {c:>2} ({class_to_label(c):<22}): {class_counts[c]:>6,} samples ({class_counts[c]/len(Y_train_cls)*100:.2f}%)", flush=True)
            
        # Distribute clusters
        k_alloc = np.zeros(num_classes, dtype=np.int32)
        for c in range(num_classes):
            count = class_counts[c]
            k_alloc[c] = min(min_k_per_class, count)
            
        remaining = total_prototypes - k_alloc.sum()
        if remaining > 0:
            # We use a power of class_counts (count ** 0.75) to distribute remaining clusters,
            # which gives rare active classes a bit more template capacity than a purely linear allocation.
            weights = (class_counts.astype(np.float32)) ** 0.75
            weights /= weights.sum()
            float_alloc = weights * remaining
            int_alloc = np.floor(float_alloc).astype(np.int32)
            k_alloc += int_alloc
            
            rem_after_int = total_prototypes - k_alloc.sum()
            if rem_after_int > 0:
                fractional_parts = float_alloc - int_alloc
                sorted_indices = np.argsort(fractional_parts)[::-1]
                for idx in sorted_indices[:rem_after_int]:
                    k_alloc[idx] += 1
                    
        print(f"\n   📊 Prototype distribution per class:", flush=True)
        for c in range(num_classes):
            print(f"      Class {c:>2} ({class_to_label(c):<22}): allocated {k_alloc[c]:>3} prototypes", flush=True)
        print(f"      Total allocated: {k_alloc.sum()} prototypes\n", flush=True)
        
        prototypes_list = []
        init_logits_list = []
        
        t_km = time.time()
        for c in range(num_classes):
            Kc = k_alloc[c]
            if Kc <= 0:
                continue
            
            X_c = X_train[Y_train_cls == c]
            
            if len(X_c) <= Kc:
                # Pad/repeat samples if we have fewer samples than Kc
                centers = X_c
                if len(centers) < Kc:
                    num_to_pad = Kc - len(centers)
                    pad_indices = np.random.choice(len(X_c), size=num_to_pad, replace=True)
                    centers = np.concatenate([centers, X_c[pad_indices]], axis=0)
            else:
                # Run MiniBatchKMeans on this class's subset of features
                km_batch = min(4000, len(X_c))
                kmeans_c = MiniBatchKMeans(n_clusters=Kc, batch_size=km_batch, random_state=42 + c, n_init=3)
                kmeans_c.fit(X_c)
                centers = kmeans_c.cluster_centers_
                
            prototypes_list.append(centers)
            
            # For each center of class c, create a soft one-hot logit vector
            logits_c = np.full((Kc, num_classes), -15.0, dtype=np.float32)
            logits_c[:, c] = 15.0
            init_logits_list.append(logits_c)
            
        print(f"✅ KMeans complete in {time.time()-t_km:.1f}s!", flush=True)
        
        init_centers = np.concatenate(prototypes_list, axis=0)
        init_logits = np.concatenate(init_logits_list, axis=0)
        
        model = SupervisedPrototypeSniper(
            K=K_CLUSTERS, 
            input_dim=570, 
            num_classes=31, 
            init_centers=init_centers, 
            init_logits=init_logits
        ).to(device)
        
    # ── 4. Set Up PyTorch Dataset & Dataloader for Training ────────
    train_dataset = PrototypeDataset(X_train, Y_train_cls, Y_train_cont)
    
    # Train on the natural distribution (without WeightedRandomSampler) to preserve true prior probabilities
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    
    # ── 5. Loss & Optimizer ───────────────────────────────────────
    criterion = DirectionAwareLoss(label_smoothing=0.15, alpha=0.01, beta=0.2).to(device)
    # Optimize prototypes (coordinates), lookup_logits, and temperature scale
    optimizer = optim.AdamW([
        {'params': model.prototypes, 'lr': LEARNING_RATE * 0.1, 'weight_decay': 1e-5},
        {'params': model.lookup_logits, 'lr': LEARNING_RATE, 'weight_decay': 1e-4},
        {'params': model.temperature, 'lr': LEARNING_RATE * 0.1}
    ])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)
    
    best_val_acc = 0.0
    
    # ── 6. Baseline Evaluation (Epoch 0) ──────────────────────────
    print("\n🕵️ Running Baseline Evaluation (Epoch 0 - Pure K-Means lookup prior)...", flush=True)
    model.eval()
    all_probs = []
    with torch.no_grad():
        for bx, _, _ in val_loader:
            bx = bx.to(device)
            logits = model(bx)
            probs  = torch.softmax(logits, dim=1).cpu().numpy()
            all_probs.append(probs)
            
    all_probs = np.concatenate(all_probs, axis=0)
    pred_val, conf_val = predict_with_frequency_normalization(all_probs, class_freqs, use_normalization=False)
    
    acc_grp = (pred_val == Yg5_val_cls).sum() / len(Yg5_val_cls) * 100
    acc_dir = (np.sign(pred_val-15) == np.sign(Yg5_val_cls-15)).sum() / len(Yg5_val_cls) * 100
    best_val_acc = acc_dir
    print(f"   Baseline - Group Match: {acc_grp:.2f}% | Direction Acc: {acc_dir:.2f}%", flush=True)
    
    # Save visual dashboard for the final index
    # Note: We read the original 295x57 matrix from val_X_path for the visualization flow plot
    try:
        last_window_orig = X_val_mmap[-1].astype(np.float32)
        save_visual_dashboard(
            tick_matrix    = last_window_orig,
            actual_body    = Yr5_val_cont[-1],
            predicted_body = class_to_pip_val(pred_val[-1]),
            predicted_prob = conf_val[-1],
            timestamp      = str(T_val[-1])[:19],
            epoch          = 0
        )
    except Exception as e:
        print(f"   ⚠️ Baseline dashboard build failed: {e}", flush=True)
        
    # ── 7. Training Loop ──────────────────────────────────────────
    print(f"\n🚀 SUPERVISED PROTOTYPE TRAINING STARTED (crash-proof)\n", flush=True)
    t_start = time.time()
    
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0
        total_batches = 0
        
        for bx, by, by_cont in train_loader:
            bx = bx.to(device)
            by = by.to(device)
            by_cont = by_cont.to(device)
            
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by, by_cont)
            
            if torch.isnan(loss) or torch.isinf(loss):
                optimizer.zero_grad()
                continue
                
            loss.backward()
            # Gradient clipping to prevent exploding updates
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item()
            total_batches += 1
            
        scheduler.step()
        torch.save(model.state_dict(), CHECKPOINT_FILE)
        avg_loss = total_loss / max(total_batches, 1)
        temp_val = model.temperature.item()
        
        print(f"   🔄 Epoch {epoch} Done | Loss: {avg_loss:.4f} | Temp scale: {temp_val:.4f} | Checkpoint saved", flush=True)
        
        # Validation Evaluation
        model.eval()
        all_probs = []
        with torch.no_grad():
            for bx, _, _ in val_loader:
                bx = bx.to(device)
                logits = model(bx)
                probs  = torch.softmax(logits, dim=1).cpu().numpy()
                all_probs.append(probs)
                
        all_probs = np.concatenate(all_probs, axis=0)
        pred_val, conf_val = predict_with_frequency_normalization(all_probs, class_freqs, use_normalization=False)
        
        acc_grp = (pred_val == Yg5_val_cls).sum() / len(Yg5_val_cls) * 100
        acc_dir = (np.sign(pred_val-15) == np.sign(Yg5_val_cls-15)).sum() / len(Yg5_val_cls) * 100
        
        non_flat_mask = (pred_val != 15)
        if non_flat_mask.sum() > 0:
            acc_dir_non_flat = (np.sign(pred_val[non_flat_mask]-15) == np.sign(Yg5_val_cls[non_flat_mask]-15)).sum() / non_flat_mask.sum() * 100
            non_flat_count = non_flat_mask.sum()
        else:
            acc_dir_non_flat = 0.0
            non_flat_count = 0
            
        if acc_dir > best_val_acc:
            best_val_acc = acc_dir
            torch.save(model.state_dict(), BEST_CHECKPOINT_FILE)
            print(f"   🏆 New best Directional Accuracy! Saved to {BEST_CHECKPOINT_FILE}", flush=True)
            
        print(f"\n   ╔══════════════════════════════════════════════════════════════╗", flush=True)
        print(f"   ║  📊 EPOCH {epoch:>5} LIVE REPORT  (UNSEEN PART_5 DATA)         ║", flush=True)
        print(f"   ║  Exact Group Match : {acc_grp:6.2f}%  (31 pip groups)           ║", flush=True)
        print(f"   ║  Direction Acc     : {acc_dir:6.2f}%  (PUMP / DUMP / Flat)      ║", flush=True)
        print(f"   ║  Non-Flat Dir Acc  : {acc_dir_non_flat:6.2f}%  (Active Signals Only)     ║", flush=True)
        print(f"   ║  Best Direction Acc: {best_val_acc:6.2f}%                            ║", flush=True)
        print(f"   ╚══════════════════════════════════════════════════════════════╝", flush=True)
        
        # Proof Table (Last 15 consecutive samples)
        print(f"\n   🔍 PROOF TABLE — Last 15 Consecutive Candles in Unseen Data:", flush=True)
        print(f"   {'Time':<22} | {'Real Pips':>10} | {'Real Group':<22} | {'AI Group (Prototype)':<22} | Conf  | R", flush=True)
        print(f"   {'─'*113}", flush=True)
        
        start_idx = max(0, N_val - 15)
        for idx in range(start_idx, N_val):
            ok = '✅' if np.sign(pred_val[idx]-15)==np.sign(Yg5_val_cls[idx]-15) else '❌'
            print(f"   {str(T_val[idx])[:19]:<22} | {Yr5_val_cont[idx]:>+10.2f}p | {class_to_label(Yg5_val_cls[idx]):<22} | {class_to_label(pred_val[idx]):<22} | {conf_val[idx]*100:>4.1f}% | {ok}", flush=True)
        print(f"   {'─'*113}\n", flush=True)
        
        # Save visual dashboard
        try:
            last_window_orig = X_val_mmap[-1].astype(np.float32)
            save_visual_dashboard(
                tick_matrix    = last_window_orig,
                actual_body    = Yr5_val_cont[-1],
                predicted_body = class_to_pip_val(pred_val[-1]),
                predicted_prob = conf_val[-1],
                timestamp      = str(T_val[-1])[:19],
                epoch          = epoch
            )
        except Exception as e:
            print(f"   ⚠️ Dashboard build failed: {e}", flush=True)
            
    print(f"\n✅ Training Complete in {time.time()-t_start:.1f}s", flush=True)

if __name__ == "__main__":
    run_supervised_prototype_matching()
