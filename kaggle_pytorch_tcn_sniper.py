import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import os, time, gc
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# ── CONFIG ───────────────────────────────────────────────────────
BATCH_SIZE        = 256
EPOCHS            = 100000
LEARNING_RATE     = 0.001
SEQ_LEN           = 295
CHECKPOINT_FILE   = 'quant_beast_checkpoint.pth'
BEST_CHECKPOINT_FILE = 'best_val_acc_checkpoint.pth'
WARMUP_EPOCHS     = 20
CACHE_DIR         = '/kaggle/working/feat_cache'  # Kaggle working dir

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

# ── DIRECTION AWARE CUSTOM LOSS ────────────────────────────────────
class DirectionAwareLoss(nn.Module):
    def __init__(self, label_smoothing=0.15, alpha=0.01, beta=0.2):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        self.alpha = alpha  # Weight for continuous regression (MSE)
        self.beta = beta    # Weight for direction sign mismatch
        
        # Build pip values tensor: [31]
        pip_vals = []
        for c in range(31):
            pip_vals.append(class_to_pip_val(c))
        self.register_buffer('pip_vals', torch.tensor(pip_vals, dtype=torch.float32))

    def forward(self, logits, targets_cls, targets_cont):
        # 1. Classification Loss (CrossEntropy)
        loss_ce = self.ce(logits, targets_cls)
        
        # 2. Differentiable Expected Pip Value
        probs = torch.softmax(logits, dim=1)  # [B, 31]
        expected_pips = torch.sum(probs * self.pip_vals, dim=1)  # [B]
        
        # Clamp inputs just to be safe
        targets_cont = torch.nan_to_num(targets_cont, nan=0.0, posinf=500.0, neginf=-500.0)
        
        # 3. Regression Loss (MSE)
        loss_reg = torch.mean((expected_pips - targets_cont) ** 2)
        
        # 4. Direction Hinge Penalty (penalize if predictions and targets have opposite signs)
        loss_dir = torch.mean(torch.relu(-expected_pips * targets_cont))
        
        total_loss = loss_ce + self.alpha * loss_reg + self.beta * loss_dir
        return total_loss

# ── PREDICTION WITH FREQUENCY NORMALIZATION ─────────────────────────
def predict_with_frequency_normalization(probs, class_freqs, flat_threshold=0.38):
    # probs is shape [B, 31]
    # class_freqs is shape [31]
    norm_probs = probs / (class_freqs + 1e-6)  # [B, 31]
    
    p_dump = probs[:, :15].sum(axis=1)    # [B]
    p_flat = probs[:, 15]                 # [B]
    p_pump = probs[:, 16:].sum(axis=1)    # [B]
    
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

# ── MODEL ─────────────────────────────────────────────────────────
class TCNResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dilation, kernel_size=5, dropout=0.2):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.act1 = nn.GELU()
        self.drop1 = nn.Dropout(dropout)
        
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.act2 = nn.GELU()
        self.drop2 = nn.Dropout(dropout)
        
        self.downsample = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()
        self.act_out = nn.GELU()

    def forward(self, x):
        res = self.downsample(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.act1(out)
        out = self.drop1(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.act2(out)
        out = self.drop2(out)
        
        return self.act_out(out + res)

class QuantTCNBeast(nn.Module):
    def __init__(self, num_channels=57, dropout=0.2):
        super().__init__()
        self.input_norm = nn.BatchNorm1d(num_channels)
        
        self.layer1 = TCNResidualBlock(num_channels, 64,  dilation=1,  kernel_size=5, dropout=dropout)
        self.layer2 = TCNResidualBlock(64,           128, dilation=2,  kernel_size=5, dropout=dropout)
        self.layer3 = TCNResidualBlock(128,          256, dilation=4,  kernel_size=5, dropout=dropout)
        self.layer4 = TCNResidualBlock(256,          512, dilation=8,  kernel_size=5, dropout=dropout)
        self.layer5 = TCNResidualBlock(512,          512, dilation=16, kernel_size=5, dropout=dropout)
        
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc   = nn.Sequential(
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 31)
        )

    def forward(self, x):
        x = x.permute(0, 2, 1) # [Batch, Channels, Length]
        x = self.input_norm(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.layer5(x)
        
        x = self.pool(x).squeeze(-1)
        return self.fc(x)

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
        lines,labs = ax_flow.get_legend_handles_labels(); lines2,labs2 = ax2.get_legend_handles_labels()
        ax_flow.legend(lines+lines2, labs+labs2, loc='upper left', facecolor='#1A1B26', edgecolor='#292E42')
        ax_ui = plt.subplot2grid((1,3),(0,2),fig=fig,facecolor='#12131F')
        ax_ui.set_title(f"Forecast vs Real (Epoch {epoch})", color='#E0E6ED', fontsize=12, fontweight='bold')
        ax_ui.set_xlim(-1,2); ax_ui.set_ylim(-30,30)
        ax_ui.axhline(0, color='#292E42', linewidth=1); ax_ui.tick_params(colors='#8892B0')
        pc = '#FF2A5F' if predicted_body < 0 else '#00FF88'
        ax_ui.add_patch(patches.Rectangle((-0.25,min(0,predicted_body)),0.5,max(abs(predicted_body),0.5),color=pc,alpha=0.9))
        lbl = f"Study\n{predicted_body:+.1f}p" if epoch<=WARMUP_EPOCHS else f"Forecast\n{predicted_body:+.1f}p\n({predicted_prob*100:.1f}%)"
        ax_ui.text(0, predicted_body+(3 if predicted_body>=0 else -6), lbl, color=pc, ha='center', fontweight='bold', fontsize=10)
        rc = '#FF2A5F' if actual_body < 0 else '#00FF88'
        ax_ui.add_patch(patches.Rectangle((0.75,min(0,actual_body)),0.5,max(abs(actual_body),0.5),color=rc,alpha=0.9))
        ax_ui.text(1, actual_body+(3 if actual_body>=0 else -6), f"Actual\n{actual_body:+.1f}p", color=rc, ha='center', fontweight='bold', fontsize=10)
        ax_ui.set_xticks([0,1]); ax_ui.set_xticklabels(['PREDICTED','ACTUAL'], color='#E0E6ED', fontweight='bold')
        ax_ui.grid(True, color='#1F2335', linestyle=':', alpha=0.5)
        plt.tight_layout()
        plt.savefig('/kaggle/working/quant_beast_dashboard.png', dpi=120, facecolor=fig.get_facecolor(), edgecolor='none')
        plt.close()
        print("   📸 Dashboard saved!", flush=True)
    except Exception as e:
        print(f"   ⚠️ Dashboard error: {e}", flush=True)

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

# ── DATASET ────────────────────────────────────────────────────────
class WindowDataset(torch.utils.data.Dataset):
    def __init__(self, X_path, meta_path):
        meta         = np.load(meta_path, allow_pickle=True)
        self.Yr5     = meta['Yr5']
        self.targets = pips_to_class(self.Yr5)
        self.T       = meta['T']
        self.P       = meta['P']
        self.X       = np.load(X_path, mmap_mode='r')  # mmap saves RAM

    def __len__(self): return len(self.targets)

    def __getitem__(self, idx):
        x_raw = np.array(self.X[idx], dtype=np.float32)
        x_raw = np.nan_to_num(x_raw, nan=0.0, posinf=500.0, neginf=-500.0)
        x = torch.from_numpy(x_raw)
        y = int(self.targets[idx])
        y_cont = float(self.Yr5[idx])
        return x, y, y_cont

# ── MAIN PIPELINE ─────────────────────────────────────────────────
def run_pipeline():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔱 SNIPER-PYTORCH | 5M CUDA TCN BEAST (UPGRADED RESIDUAL ARCHITECTURE)", flush=True)
    print(f"   Device: {device}\n", flush=True)

    csvs = sorted([os.path.join(r,f) for r,_,files in os.walk('/kaggle/input') for f in files if f.endswith('.csv')])
    if len(csvs) < 2:
        csvs = sorted([f for f in os.listdir('.') if f.endswith('.csv')])
    if len(csvs) < 2:
        return print("❌ Not enough CSV files found!")

    train_csvs = csvs[:-1]
    test_csvs  = [csvs[-1]]

    print(f"📦 PHASE 1: Extracting & Caching (float16 windows)...\n", flush=True)
    all_cache = {}

    for path in train_csvs + test_csvs:
        base = os.path.splitext(os.path.basename(path))[0]
        X_path = os.path.join(CACHE_DIR, f"X_{base}.npy")
        meta_path = os.path.join(CACHE_DIR, f"meta_{base}.npz")
        
        if os.path.exists(X_path) and os.path.exists(meta_path):
            print(f"   ✅ Cache found: {base} — skipping extraction.", flush=True)
            all_cache[path] = (X_path, meta_path)
            continue
            
        print(f"   ⏳ Extracting & Caching: {os.path.basename(path)}...", flush=True)
        try:
            extract_and_cache(path, CACHE_DIR)
            if os.path.exists(X_path) and os.path.exists(meta_path):
                all_cache[path] = (X_path, meta_path)
                gc.collect()
                if torch.cuda.is_available(): torch.cuda.empty_cache()
            else:
                raise RuntimeError(f"❌ Cache files were not created successfully for {base}")
        except Exception as e:
            raise RuntimeError(f"❌ Feature extraction failed for {base}: {e}")

    print(f"\n📂 Loading validation: {os.path.basename(test_csvs[0])}", flush=True)
    val_Xp, val_mp = all_cache[test_csvs[0]]
    val_dataset    = WindowDataset(val_Xp, val_mp)
    val_loader     = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    Yr5_ex_np      = val_dataset.Yr5
    Yg5_ex_np      = pips_to_class(Yr5_ex_np)
    T_ex           = val_dataset.T
    print(f"   Validation set: {len(val_dataset):,} candles\n", flush=True)

    print(f"📂 Combining all training chunks...", flush=True)
    train_datasets = []
    for csv_path in train_csvs:
        if csv_path not in all_cache: continue
        tr_Xp, tr_mp = all_cache[csv_path]
        train_datasets.append(WindowDataset(tr_Xp, tr_mp))
    
    if not train_datasets:
        return print("❌ No training datasets successfully loaded!")
    
    train_dataset = torch.utils.data.ConcatDataset(train_datasets)
    print(f"   Combined training dataset size: {len(train_dataset):,} candles", flush=True)

    # Class distribution and base-rate calculations
    all_tr_targets = np.concatenate([ds.targets for ds in train_datasets])
    print(f"\n📊 CLASS DISTRIBUTION ACROSS ALL 4 YEARS OF TRAINING DATA:", flush=True)
    print(f"   {'Group':<5} | {'Label':<20} | {'Count':<10}", flush=True)
    print(f"   {'─'*45}", flush=True)
    uc, cnt = np.unique(all_tr_targets, return_counts=True)
    for c, n in zip(uc, cnt):
        print(f"   Group {c:<2d} | {class_to_label(c):<20} | {n:<10,d}", flush=True)
    print(f"   {'─'*45}\n", flush=True)

    # Prepare class frequency array for frequency-normalization predictions
    class_counts = np.bincount(all_tr_targets, minlength=31)
    class_freqs = class_counts / (class_counts.sum() + 1e-6)

    # Weighted sampler to balance training batches
    wd = {c: 1.0/(n+10) for c, n in zip(uc, cnt)}
    sw = np.array([wd[t] for t in all_tr_targets], dtype=np.float32)
    sampler = torch.utils.data.WeightedRandomSampler(sw, len(sw), replacement=True)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=sampler, num_workers=0)

    # Build Model
    model = QuantTCNBeast(num_channels=57).to(device)
    if os.path.exists(CHECKPOINT_FILE):
        try:
            model.load_state_dict(torch.load(CHECKPOINT_FILE, map_location=device))
            print(f"   📂 Checkpoint loaded: {CHECKPOINT_FILE}", flush=True)
        except Exception as e:
            print(f"   ⚠️ Checkpoint error: {e}", flush=True)

    # Upgrade to Direction-Aware custom loss
    criterion = DirectionAwareLoss(label_smoothing=0.15, alpha=0.01, beta=0.2).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-2)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)

    best_val_acc = 0.0

    # BASELINE EVALUATION (Epoch 0)
    print(f"🕵️ Running Baseline Evaluation (Epoch 0)...", flush=True)
    model.eval()
    all_probs = []
    with torch.no_grad():
        for bx, _, _ in val_loader:
            logits = model(bx.to(device))
            probs  = torch.softmax(logits, dim=1).cpu().numpy()
            all_probs.append(probs)

    all_probs = np.concatenate(all_probs, axis=0)
    pred_5m, max_p_5m = predict_with_frequency_normalization(all_probs, class_freqs, flat_threshold=0.38)
    
    acc_grp  = (pred_5m == Yg5_ex_np).sum() / len(Yg5_ex_np) * 100
    acc_dir  = (np.sign(pred_5m-15) == np.sign(Yg5_ex_np-15)).sum() / len(Yg5_ex_np) * 100
    best_val_acc = acc_dir
    
    print(f"   Baseline - Exact Group Match: {acc_grp:.2f}% | Direction Acc: {acc_dir:.2f}%", flush=True)
    save_visual_dashboard(
        tick_matrix    = val_dataset.X[-1].astype(np.float32),
        actual_body    = Yr5_ex_np[-1],
        predicted_body = class_to_pip_val(pred_5m[-1]),
        predicted_prob = max_p_5m[-1],
        timestamp      = str(T_ex[-1])[:19],
        epoch          = 0)

    print(f"🚀 PHASE 2: 24/7 TRAINING STARTED (crash-proof)\n", flush=True)
    t_start = time.time()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        current_lr = 0.002 if epoch <= WARMUP_EPOCHS else LEARNING_RATE
        for pg in optimizer.param_groups: pg['lr'] = current_lr

        total_loss = total_batches = 0
        print(f"   📖 [Epoch {epoch}] Training on combined dataset ({len(train_dataset):,} samples)...", flush=True)

        for bx, by, by_cont in train_loader:
            bx = bx.to(device)
            by = by.long().to(device)
            by_cont = by_cont.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by, by_cont)
            if torch.isnan(loss) or torch.isinf(loss):
                print("   ⚠️ NaN/Inf loss detected in batch — skipping!", flush=True)
                optimizer.zero_grad()
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()
            total_batches += 1

        scheduler.step()
        torch.save(model.state_dict(), CHECKPOINT_FILE)
        avg_loss = total_loss / max(total_batches, 1)
        w_sum    = sum(p.abs().sum().item() for p in model.parameters())
        print(f"\n   🔄 Epoch {epoch} Done | Loss: {avg_loss:.4f} | lr: {current_lr:.5f} | W: {w_sum:.2f} | ✅ Saved Checkpoint", flush=True)

        # LIVE REPORT (every epoch)
        model.eval()
        all_probs = []
        with torch.no_grad():
            for bx, _, _ in val_loader:
                logits = model(bx.to(device))
                probs  = torch.softmax(logits, dim=1).cpu().numpy()
                all_probs.append(probs)

        all_probs = np.concatenate(all_probs, axis=0)
        pred_5m, max_p_5m = predict_with_frequency_normalization(all_probs, class_freqs, flat_threshold=0.38)
        
        acc_grp  = (pred_5m == Yg5_ex_np).sum() / len(Yg5_ex_np) * 100
        acc_dir  = (np.sign(pred_5m-15) == np.sign(Yg5_ex_np-15)).sum() / len(Yg5_ex_np) * 100

        # Custom Evaluation excluding Flat predictions
        non_flat_mask = (pred_5m != 15)
        if non_flat_mask.sum() > 0:
            non_flat_preds = pred_5m[non_flat_mask]
            non_flat_targets = Yg5_ex_np[non_flat_mask]
            acc_dir_non_flat = (np.sign(non_flat_preds - 15) == np.sign(non_flat_targets - 15)).sum() / len(non_flat_targets) * 100
            non_flat_count = non_flat_mask.sum()
        else:
            acc_dir_non_flat = 0.0
            non_flat_count = 0

        # Check for new best Directional Accuracy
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

        # PROOF TABLE
        print(f"\n   🔍 PROOF TABLE — Last 15 Consecutive Candles in Unseen Data:", flush=True)
        print(f"   {'Time':<22} | {'Real Pips':>10} | {'Real Group':<22} | {'AI Group':<22} | Conf  | R", flush=True)
        print(f"   {'─'*108}", flush=True)

        total_val_candles = len(pred_5m)
        start_idx = max(0, total_val_candles - 15)
        for idx in range(start_idx, total_val_candles):
            ok = '✅' if np.sign(pred_5m[idx]-15)==np.sign(Yg5_ex_np[idx]-15) else '❌'
            print(f"   {str(T_ex[idx])[:19]:<22} | {Yr5_ex_np[idx]:>+10.2f}p | {class_to_label(Yg5_ex_np[idx]):<22} | {class_to_label(pred_5m[idx]):<22} | {max_p_5m[idx]*100:>4.1f}% | {ok}", flush=True)
        print(f"   {'─'*108}\n", flush=True)

        # Dashboard
        try:
            save_visual_dashboard(
                tick_matrix    = val_dataset.X[-1].astype(np.float32),
                actual_body    = Yr5_ex_np[-1],
                predicted_body = class_to_pip_val(pred_5m[-1]),
                predicted_prob = max_p_5m[-1],
                timestamp      = str(T_ex[-1])[:19],
                epoch          = epoch)
        except Exception as e:
            print(f"   ⚠️ Dashboard: {e}", flush=True)

    print(f"\n✅ Training Complete in {time.time()-t_start:.1f}s", flush=True)

if __name__ == "__main__":
    run_pipeline()
