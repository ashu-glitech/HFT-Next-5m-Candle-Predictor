import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import (
    LogisticRegression, SGDClassifier, RidgeClassifier,
    PassiveAggressiveClassifier, Perceptron
)
from sklearn.ensemble import (
    RandomForestClassifier, ExtraTreesClassifier, IsolationForest,
    AdaBoostClassifier, BaggingClassifier, GradientBoostingClassifier,
    HistGradientBoostingClassifier
)
from sklearn.svm import SVC, LinearSVC, NuSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
import xgboost as xgb
import os, gc, time
import joblib
import warnings
warnings.filterwarnings('ignore')

# Fallback imports for LightGBM and CatBoost
try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    from sklearn.ensemble import GradientBoostingClassifier
    HAS_LGB = False

try:
    import catboost as cb
    HAS_CB = True
except ImportError:
    from sklearn.ensemble import HistGradientBoostingClassifier
    HAS_CB = False

# ── CONFIG ────────────────────────────────────────────────────────
LOOKBACK      = 10    
SUMMARY_FEATS = 64    
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def get_fracdiff_weights(d, size):
    w = [1.0]
    for k in range(1, size):
        w.append(-w[-1] / k * (d - k + 1))
    return np.array(w[::-1], dtype=np.float32)

def hurst(s, N):
    rs = (s.rolling(N, min_periods=2).max() - s.rolling(N, min_periods=2).min()) / (s.rolling(N, min_periods=2).std().fillna(1e-5) + 1e-5)
    return np.log(rs + 1e-5) / np.log(N)

def build_dataset(df_or_path, timeframe='5min'):
    # If df_or_path is a path string, process chunk-by-chunk to save RAM
    if isinstance(df_or_path, str):
        path = df_or_path
        cols = pd.read_csv(path, nrows=1).columns.tolist()
        use_cols = [c for c in ['datetime','ask','bid','bid_vol','ask_vol'] if c in cols]
        
        all_snap_feats = []
        all_targets = []
        all_times = []
        prev_overlap_df = None
        
        # Process ticks in chunks of 500,000 rows
        for chunk in pd.read_csv(path, usecols=use_cols, chunksize=500000):
            for col in ['ask','bid','bid_vol','ask_vol']:
                if col in chunk.columns:
                    chunk[col] = pd.to_numeric(chunk[col], errors='coerce').astype(np.float32)
            chunk['dt'] = pd.to_datetime(chunk['datetime'], errors='coerce')
            chunk.drop(columns=['datetime'], inplace=True, errors='ignore')
            chunk.dropna(subset=['dt'], inplace=True)
            if len(chunk) == 0: continue
            chunk.sort_values('dt', inplace=True)
            chunk.reset_index(drop=True, inplace=True)
            
            chunk['mid'] = (chunk['ask'] + chunk['bid']) / 2.0
            chunk['spread'] = (chunk['ask'] - chunk['bid']) * 100000.0
            
            bid_p = chunk['bid'].shift(1)
            ask_p = chunk['ask'].shift(1)
            ofi  = np.where(chunk['bid'] > bid_p, chunk['bid_vol'], np.where(chunk['bid'] < bid_p, -chunk['bid_vol'], 0))
            ofi += np.where(chunk['ask'] < ask_p, chunk['ask_vol'], np.where(chunk['ask'] > ask_p, -chunk['ask_vol'], 0))
            chunk['ofi'] = ofi.astype(np.float32)
            
            chunk.set_index('dt', inplace=True)
            chunk['dt_var'] = chunk.index.to_series().diff().dt.total_seconds().fillna(0).values
            
            c_1s = chunk.resample('1s').agg({
                'mid': 'last', 'spread': 'mean', 'ofi': 'sum', 'bid_vol': 'sum', 'ask_vol': 'sum', 'dt_var': 'var'
            }).rename(columns={
                'mid': 'mid_last', 'spread': 'spread_mean', 'ofi': 'ofi_sum', 'bid_vol': 'bid_vol_sum', 'ask_vol': 'ask_vol_sum'
            })
            
            if prev_overlap_df is not None:
                c_1s_full = pd.concat([prev_overlap_df, c_1s])
                overlap_len = len(prev_overlap_df)
            else:
                c_1s_full = c_1s
                overlap_len = 0
                
            c_1s_full[['mid_last', 'spread_mean']] = c_1s_full[['mid_last', 'spread_mean']].ffill()
            c_1s_full.fillna(0, inplace=True)
            
            prev_overlap_df = c_1s.iloc[-1000:] if len(c_1s) > 1000 else c_1s
            
            N_rows = len(c_1s_full)
            feat_np = np.zeros((N_rows, 64), dtype=np.float32)
            
            v1_sum = (c_1s_full['mid_last'].diff().fillna(0) * 100000).astype(np.float32)
            total_vol = c_1s_full['bid_vol_sum'] + c_1s_full['ask_vol_sum']
            vol_20 = v1_sum.rolling(20, min_periods=1).std().fillna(1e-5)
            mean_100 = c_1s_full['mid_last'].rolling(100, min_periods=1).mean()
            std_100 = c_1s_full['mid_last'].rolling(100, min_periods=1).std().fillna(1e-5)
            high_100 = c_1s_full['mid_last'].rolling(100, min_periods=1).max()
            low_100 = c_1s_full['mid_last'].rolling(100, min_periods=1).min()
            
            feat_np[:, 51] = (v1_sum.abs() / np.log1p(total_vol + 1e-5)).astype(np.float32)
            feat_np[:, 52] = (c_1s_full['ofi_sum'] / (vol_20 + 1e-5)).astype(np.float32)
            feat_np[:, 53] = ((c_1s_full['mid_last'] - mean_100) / (std_100 + 1e-5)).astype(np.float32)
            feat_np[:, 54] = (np.log1p(total_vol) / (v1_sum.abs() + 1e-5)).astype(np.float32)
            feat_np[:, 55] = (np.minimum(high_100 - c_1s_full['mid_last'], c_1s_full['mid_last'] - low_100) * 100000).astype(np.float32)
            feat_np[:, 56] = (c_1s_full['ofi_sum'] / (v1_sum.abs() + 1e-5)).astype(np.float32)
            
            feat_0 = (c_1s_full['mid_last'].diff(5).fillna(0) * 100000).astype(np.float32)
            feat_np[:, 0] = feat_0
            feat_1 = (c_1s_full['mid_last'].diff(15).fillna(0) * 100000).astype(np.float32)
            feat_np[:, 1] = feat_1
            feat_2 = (c_1s_full['mid_last'].diff(60).fillna(0) * 100000).astype(np.float32)
            feat_np[:, 2] = feat_2
            
            feat_np[:, 3] = feat_0.rolling(15, min_periods=1).std().fillna(0).astype(np.float32)
            feat_np[:, 4] = feat_0.abs().rolling(15, min_periods=1).max().fillna(0).astype(np.float32)
            feat_np[:, 5] = (c_1s_full['mid_last'].diff(10).fillna(0) * 100000).astype(np.float32)
            feat_np[:, 6] = feat_0.rolling(15, min_periods=1).var().fillna(0).astype(np.float32)
            
            feat_7 = feat_0.diff(5).fillna(0).astype(np.float32)
            feat_np[:, 7] = feat_7
            
            feat_np[:, 8] = feat_1.diff(15).fillna(0).astype(np.float32)
            feat_np[:, 9] = c_1s_full['mid_last'].rolling(15, min_periods=1).std().fillna(0).astype(np.float32)
            feat_np[:, 10] = feat_7.abs().rolling(15, min_periods=1).max().fillna(0).astype(np.float32)
            feat_np[:, 11] = (feat_7 * np.log1p(total_vol)).astype(np.float32)
            feat_np[:, 12] = (feat_0 / (feat_0.abs().rolling(15, min_periods=1).sum() + 1e-5)).astype(np.float32)
            
            cvd_60 = (c_1s_full['ask_vol_sum'] - c_1s_full['bid_vol_sum']).rolling(60, min_periods=1).sum()
            feat_np[:, 13] = cvd_60.fillna(0).astype(np.float32)
            feat_np[:, 14] = (cvd_60.diff(5).fillna(0) - feat_0).astype(np.float32)
            
            ofi_rolling_mean = c_1s_full['ofi_sum'].rolling(60, min_periods=1).mean()
            ofi_rolling_std = c_1s_full['ofi_sum'].rolling(60, min_periods=1).std().fillna(1e-5)
            feat_np[:, 15] = ((c_1s_full['ofi_sum'] - ofi_rolling_mean) / (ofi_rolling_std + 1e-5)).fillna(0).astype(np.float32)
            
            feat_np[:, 16] = c_1s_full['spread_mean'].diff(5).fillna(0).astype(np.float32)
            feat_np[:, 17] = (c_1s_full['spread_mean'] / (c_1s_full['spread_mean'].rolling(60, min_periods=1).mean() + 1e-5)).fillna(1.0).astype(np.float32)
            
            p_bid = (c_1s_full['bid_vol_sum'] + 1e-5) / (total_vol + 2e-5)
            p_ask = 1.0 - p_bid
            entropy = - (p_bid * np.log2(p_bid + 1e-5) + p_ask * np.log2(p_ask + 1e-5))
            feat_np[:, 18] = entropy.rolling(30, min_periods=1).mean().fillna(0).astype(np.float32)
            
            feat_np[:, 19] = (feat_0.rolling(60, min_periods=1).var() / np.sqrt(60)).fillna(0).astype(np.float32)
            feat_np[:, 20] = (c_1s_full['mid_last'].diff(3).fillna(0) * 100000).astype(np.float32)
            feat_np[:, 21] = c_1s_full['spread_mean'].rolling(5, min_periods=1).mean().astype(np.float32)
            feat_np[:, 22] = v1_sum.rolling(5, min_periods=1).mean().astype(np.float32)
            
            # ── Advanced Math
            w_fd = get_fracdiff_weights(0.38, 30)
            padded_price = np.pad(c_1s_full['mid_last'].values, (29, 0), mode='edge')
            fd_price = np.convolve(padded_price, w_fd, mode='valid')
            fd_pips = fd_price * 100000
            feat_np[:, 23] = (fd_pips - pd.Series(fd_pips).rolling(300, min_periods=1).mean().values).astype(np.float32)
            
            feat_np[:, 24] = c_1s_full['ofi_sum'].rolling(5, min_periods=1).sum().fillna(0).astype(np.float32)
            feat_np[:, 25] = c_1s_full['ofi_sum'].rolling(15, min_periods=1).sum().fillna(0).astype(np.float32)
            feat_np[:, 26] = c_1s_full['ofi_sum'].rolling(30, min_periods=1).sum().fillna(0).astype(np.float32)
            feat_np[:, 27] = c_1s_full['ofi_sum'].rolling(60, min_periods=1).sum().fillna(0).astype(np.float32)
            
            bv = pd.Series(np.where(v1_sum > 0, total_vol, np.where(v1_sum < 0, 0, total_vol / 2)), index=c_1s_full.index)
            sv = total_vol - bv
            feat_np[:, 28] = c_1s_full['ofi_sum'].astype(np.float32)
            feat_np[:, 29] = (c_1s_full['ask_vol_sum'] / (c_1s_full['bid_vol_sum'] + 1e-5)).astype(np.float32)
            
            feat_np[:, 30] = c_1s_full['dt_var'].rolling(30, min_periods=1).var().fillna(0).astype(np.float32)
            feat_np[:, 31] = (c_1s_full['spread_mean'] / (total_vol + 1e-5)).rolling(15, min_periods=1).mean().fillna(0).astype(np.float32)
            
            feat_np[:, 32] = hurst(c_1s_full['mid_last'], 100).fillna(0.5).astype(np.float32)
            feat_np[:, 33] = v1_sum.rolling(50, min_periods=1).var().fillna(0).astype(np.float32)
            feat_np[:, 34] = (vol_20 / (vol_20.rolling(100, min_periods=1).mean() + 1e-5)).astype(np.float32)
            feat_np[:, 35] = hurst(c_1s_full['mid_last'], 50).fillna(0.5).astype(np.float32)
            feat_np[:, 36] = v1_sum.rolling(20, min_periods=1).var().fillna(0).astype(np.float32)
            
            p_vol = (c_1s_full['bid_vol_sum'] + 1e-2) / (total_vol + 2e-2)
            q_vol = 1.0 - p_vol
            kl_div = p_vol * np.log((p_vol + 1e-8) / (q_vol + 1e-8)) + q_vol * np.log((q_vol + 1e-8) / (p_vol + 1e-8))
            feat_np[:, 37] = kl_div.rolling(15, min_periods=1).mean().fillna(0).astype(np.float32)
            
            p_lead_v = (v1_sum * total_vol.shift(1).fillna(0)).rolling(15, min_periods=1).mean()
            feat_np[:, 38] = p_lead_v.fillna(0).astype(np.float32)
            feat_np[:, 39] = (v1_sum * total_vol).rolling(30, min_periods=1).sum().fillna(0).astype(np.float32)
            
            secs = c_1s_full.index.minute * 60 + c_1s_full.index.second
            time_to_close = 300 - (secs % 300)
            for h in range(1, 5):
                feat_np[:, 39 + 2*h - 1] = np.sin(time_to_close * (h * 2 * np.pi / 300)).astype(np.float32)
                feat_np[:, 39 + 2*h]     = np.cos(time_to_close * (h * 2 * np.pi / 300)).astype(np.float32)
            feat_np[:, 48] = (c_1s_full['spread_mean'] / (c_1s_full['spread_mean'].rolling(100, min_periods=1).mean() + 1e-5)).astype(np.float32)
            feat_np[:, 49] = v1_sum.rolling(500, min_periods=1).std().fillna(0).astype(np.float32)
            feat_np[:, 50] = (v1_sum ** 2).rolling(50, min_periods=1).sum().fillna(0).astype(np.float32)
            
            cum_vol = (c_1s_full['bid_vol_sum'] + c_1s_full['ask_vol_sum']).cumsum()
            cum_pv = (c_1s_full['mid_last'] * (c_1s_full['bid_vol_sum'] + c_1s_full['ask_vol_sum'])).cumsum()
            vwap = cum_pv / (cum_vol + 1e-5)
            vwap_std = c_1s_full['mid_last'].rolling(100, min_periods=1).std().fillna(1e-5)
            feat_np[:, 57] = ((c_1s_full['mid_last'] - vwap) / (vwap_std + 1e-5)).astype(np.float32)
            
            vol_delta = c_1s_full['bid_vol_sum'] - c_1s_full['ask_vol_sum']
            cvd = vol_delta.cumsum()
            feat_np[:, 58] = (c_1s_full['mid_last'].diff(5).fillna(0) * cvd.diff(5).fillna(0)).astype(np.float32)
            
            sd = (np.sign(v1_sum) == np.sign(v1_sum.shift(1))).astype(np.float32)
            sig_cons = sd.rolling(15, min_periods=1).mean().fillna(0)
            feat_np[:, 59] = (np.log1p(vol_20) * (1.0 - np.abs(sig_cons))).astype(np.float32)
            
            bid_p_approx = c_1s_full['mid_last'] - (c_1s_full['spread_mean'] / 200000.0)
            ask_p_approx = c_1s_full['mid_last'] + (c_1s_full['spread_mean'] / 200000.0)
            micro_price = (c_1s_full['ask_vol_sum'] * bid_p_approx + c_1s_full['bid_vol_sum'] * ask_p_approx) / (c_1s_full['bid_vol_sum'] + c_1s_full['ask_vol_sum'] + 1e-5)
            no_vol = (c_1s_full['bid_vol_sum'] + c_1s_full['ask_vol_sum']) == 0
            micro_price[no_vol] = c_1s_full['mid_last'][no_vol]
            feat_np[:, 60] = ((micro_price - c_1s_full['mid_last']) * 100000).astype(np.float32)
            
            feat_np[:, 61] = (1.0 / (c_1s_full['dt_var'].rolling(15, min_periods=1).mean().fillna(0) + 1e-5)).astype(np.float32)
            feat_np[:, 62] = c_1s_full['ofi_sum'].diff(5).fillna(0).astype(np.float32)
            
            long_term_vol = v1_sum.rolling(100, min_periods=1).std().fillna(1e-5)
            feat_np[:, 63] = (vol_20 / (long_term_vol + 1e-5)).astype(np.float32)
            
            feat_np = np.nan_to_num(feat_np, nan=0.0, posinf=0.0, neginf=0.0)
            
            mask_5m = (c_1s_full.index.minute % 5 == 4) & (c_1s_full.index.second == 59)
            snaps = np.where(mask_5m)[0]
            
            for idx in snaps:
                if idx < overlap_len or idx < 2700 or idx + 300 >= len(c_1s_full):
                    continue
                # Exclude flat weekend/holiday candles with zero volume in last 5 minutes (300 seconds)
                vol_5m = c_1s_full['bid_vol_sum'].iloc[idx-299:idx+1].sum() + c_1s_full['ask_vol_sum'].iloc[idx-299:idx+1].sum()
                if vol_5m == 0:
                    continue
                all_snap_feats.append(feat_np[idx])
                pips_ret = (c_1s_full['mid_last'].iloc[idx + 300] - c_1s_full['mid_last'].iloc[idx]) * 100000
                all_targets.append(pips_ret)
                all_times.append(c_1s_full.index[idx + 300])
                
            del c_1s, c_1s_full, feat_np; gc.collect()
            
        if not all_snap_feats:
            return np.empty((0, LOOKBACK, SUMMARY_FEATS), dtype=np.float32), np.empty(0, dtype=np.float32), np.empty(0)
            
        snap_feats_np = np.array(all_snap_feats, dtype=np.float32)
        targets_np = np.array(all_targets, dtype=np.float32)
        times_np = np.array(all_times)
        
        X_list, Y_list, T_list = [], [], []
        for s in range(LOOKBACK - 1, len(snap_feats_np)):
            seq = snap_feats_np[s - (LOOKBACK - 1) : s + 1]
            X_list.append(seq)
            Y_list.append(targets_np[s])
            T_list.append(times_np[s])
            
        return np.array(X_list, dtype=np.float32), np.array(Y_list, dtype=np.float32), np.array(T_list)
        
    else:
        # Work on a copy to avoid SettingWithCopyWarning
        df_copy = df_or_path.copy()
        df_copy['dt'] = pd.to_datetime(df_copy['datetime'], errors='coerce')
        df_copy.dropna(subset=['dt'], inplace=True)
        df_copy.sort_values('dt', inplace=True)
        df_copy.reset_index(drop=True, inplace=True)
        
        df_copy['ask'] = pd.to_numeric(df_copy['ask'], errors='coerce').astype(np.float32)
        df_copy['bid'] = pd.to_numeric(df_copy['bid'], errors='coerce').astype(np.float32)
        df_copy['ask_vol'] = pd.to_numeric(df_copy['ask_vol'], errors='coerce').astype(np.float32)
        df_copy['bid_vol'] = pd.to_numeric(df_copy['bid_vol'], errors='coerce').astype(np.float32)
        
        df_copy['mid'] = (df_copy['ask'] + df_copy['bid']) / 2.0
        df_copy['spread'] = (df_copy['ask'] - df_copy['bid']) * 100000.0
        
        bid_p = df_copy['bid'].shift(1)
        ask_p = df_copy['ask'].shift(1)
        ofi  = np.where(df_copy['bid'] > bid_p, df_copy['bid_vol'], np.where(df_copy['bid'] < bid_p, -df_copy['bid_vol'], 0))
        ofi += np.where(df_copy['ask'] < ask_p, df_copy['ask_vol'], np.where(df_copy['ask'] > ask_p, -df_copy['ask_vol'], 0))
        df_copy['ofi'] = ofi.astype(np.float32)
        
        df_copy.set_index('dt', inplace=True)
        df_copy['dt_var'] = df_copy.index.to_series().diff().dt.total_seconds().fillna(0).values
        
        df_1s = df_copy.resample('1s').agg({
            'mid': 'last', 'spread': 'mean', 'ofi': 'sum', 'bid_vol': 'sum', 'ask_vol': 'sum', 'dt_var': 'var'
        }).rename(columns={
            'mid': 'mid_last', 'spread': 'spread_mean', 'ofi': 'ofi_sum', 'bid_vol': 'bid_vol_sum', 'ask_vol': 'ask_vol_sum'
        })
        del df_copy; gc.collect()
        
        df_1s[['mid_last', 'spread_mean']] = df_1s[['mid_last', 'spread_mean']].ffill()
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
        
        cvd_60 = (df_1s['ask_vol_sum'] - df_1s['bid_vol_sum']).rolling(60, min_periods=1).sum()
        feat_np[:, 13] = cvd_60.fillna(0).astype(np.float32)
        feat_np[:, 14] = (cvd_60.diff(5).fillna(0) - feat_0).astype(np.float32)
        
        ofi_rolling_mean = df_1s['ofi_sum'].rolling(60, min_periods=1).mean()
        ofi_rolling_std = df_1s['ofi_sum'].rolling(60, min_periods=1).std().fillna(1e-5)
        feat_np[:, 15] = ((df_1s['ofi_sum'] - ofi_rolling_mean) / (ofi_rolling_std + 1e-5)).fillna(0).astype(np.float32)
        
        feat_np[:, 16] = df_1s['spread_mean'].diff(5).fillna(0).astype(np.float32)
        feat_np[:, 17] = (df_1s['spread_mean'] / (df_1s['spread_mean'].rolling(60, min_periods=1).mean() + 1e-5)).fillna(1.0).astype(np.float32)
        
        p_bid = (df_1s['bid_vol_sum'] + 1e-5) / (total_vol + 2e-5)
        p_ask = 1.0 - p_bid
        entropy = - (p_bid * np.log2(p_bid + 1e-5) + p_ask * np.log2(p_ask + 1e-5))
        feat_np[:, 18] = entropy.rolling(30, min_periods=1).mean().fillna(0).astype(np.float32)
        
        feat_np[:, 19] = (feat_0.rolling(60, min_periods=1).var() / np.sqrt(60)).fillna(0).astype(np.float32)
        feat_np[:, 20] = (df_1s['mid_last'].diff(3).fillna(0) * 100000).astype(np.float32)
        feat_np[:, 21] = df_1s['spread_mean'].rolling(5, min_periods=1).mean().astype(np.float32)
        feat_np[:, 22] = v1_sum.rolling(5, min_periods=1).mean().astype(np.float32)
        
        # ── Advanced Math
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
        
        feat_np = np.nan_to_num(feat_np, nan=0.0, posinf=0.0, neginf=0.0)
        
        mask_5m = (df_1s.index.minute % 5 == 4) & (df_1s.index.second == 59)
        snaps = np.where(mask_5m)[0]
        
        X_list, y_list, t_list = [], [], []
        for idx in snaps:
            if idx < 2700 or idx + 300 >= len(df_1s):
                continue
            # Exclude flat weekend/holiday candles with zero volume in last 5 minutes (300 seconds)
            vol_5m = df_1s['bid_vol_sum'].iloc[idx-299:idx+1].sum() + df_1s['ask_vol_sum'].iloc[idx-299:idx+1].sum()
            if vol_5m == 0:
                continue
                
            seq = [feat_np[idx - k * 300] for k in reversed(range(LOOKBACK))]
            X_list.append(np.array(seq, dtype=np.float32))
            
            pips_ret = (df_1s['mid_last'].iloc[idx + 300] - df_1s['mid_last'].iloc[idx]) * 100000
            y_list.append(pips_ret)
            t_list.append(df_1s.index[idx + 300])
            
        return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.float32), np.array(t_list)

# ── SPECIALIST NEURAL ARCHITECTURES (10 DEEP MODELS) ──────────────────

# Model 1: GRU (Gated Recurrent Unit)
class JointGRUSniper(nn.Module):
    def __init__(self, feat_dim=SUMMARY_FEATS, hidden=256):
        super().__init__()
        self.gru = nn.GRU(feat_dim, hidden, num_layers=2, batch_first=True, dropout=0.3)
        self.head = nn.Sequential(
            nn.Linear(hidden, 128), nn.LeakyReLU(0.1), nn.Dropout(0.5), nn.Linear(128, 1)
        )
    def forward(self, x):
        _, h = self.gru(x)
        return self.head(h[-1]).squeeze(-1)

# Model 2: LSTM (Long Short-Term Memory)
class JointLSTMSniper(nn.Module):
    def __init__(self, feat_dim=SUMMARY_FEATS, hidden=256):
        super().__init__()
        self.lstm = nn.LSTM(feat_dim, hidden, num_layers=2, batch_first=True, dropout=0.3)
        self.head = nn.Sequential(
            nn.Linear(hidden, 128), nn.LeakyReLU(0.1), nn.Dropout(0.5), nn.Linear(128, 1)
        )
    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.head(h[-1]).squeeze(-1)

# Model 3: MLP (Multi-Layer Perceptron)
class JointMLPSniper(nn.Module):
    def __init__(self, input_dim=LOOKBACK*SUMMARY_FEATS, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.LayerNorm(hidden), nn.LeakyReLU(0.1),
            nn.Dropout(0.5), nn.Linear(hidden, 128), nn.LeakyReLU(0.1),
            nn.Dropout(0.5), nn.Linear(128, 1)
        )
    def forward(self, x):
        return self.net(x.reshape(x.shape[0], -1)).squeeze(-1)

# Model 4: Bidirectional LSTM
class JointBiLSTMSniper(nn.Module):
    def __init__(self, feat_dim=SUMMARY_FEATS, hidden=128):
        super().__init__()
        self.lstm = nn.LSTM(feat_dim, hidden, num_layers=2, batch_first=True, dropout=0.3, bidirectional=True)
        self.head = nn.Sequential(
            nn.Linear(hidden * 2, 64), nn.LeakyReLU(0.1), nn.Dropout(0.4), nn.Linear(64, 1)
        )
    def forward(self, x):
        _, (h, _) = self.lstm(x)
        h_cat = torch.cat([h[-2], h[-1]], dim=-1)
        return self.head(h_cat).squeeze(-1)

# Model 5: 1D-CNN
class JointCNN1DSniper(nn.Module):
    def __init__(self, feat_dim=SUMMARY_FEATS):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(feat_dim, 128, kernel_size=3, padding=1), nn.ReLU(), nn.Dropout(0.3),
            nn.Conv1d(128, 64, kernel_size=3, padding=1), nn.ReLU(), nn.Dropout(0.3),
        )
        self.head = nn.Sequential(
            nn.Linear(64 * LOOKBACK, 128), nn.LeakyReLU(0.1), nn.Dropout(0.4), nn.Linear(128, 1)
        )
    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.conv(x)
        return self.head(x.reshape(x.shape[0], -1)).squeeze(-1)

# Model 6: Transformer Encoder with Self-Attention
class JointTransformerSniper(nn.Module):
    def __init__(self, feat_dim=SUMMARY_FEATS, hidden=128, nhead=4, layers=2):
        super().__init__()
        self.input_proj = nn.Linear(feat_dim, hidden)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden, nhead=nhead, dim_feedforward=hidden*2, dropout=0.3, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=layers)
        self.head = nn.Sequential(
            nn.Linear(hidden * LOOKBACK, 64), nn.LeakyReLU(0.1), nn.Dropout(0.4), nn.Linear(64, 1)
        )
    def forward(self, x):
        x = self.input_proj(x)
        x = self.transformer(x)
        return self.head(x.reshape(x.shape[0], -1)).squeeze(-1)

# Model 7: Temporal Convolutional Network (TCN)
class JointTCNSniper(nn.Module):
    def __init__(self, feat_dim=SUMMARY_FEATS, channels=[64, 32]):
        super().__init__()
        self.conv1 = nn.Conv1d(feat_dim, channels[0], kernel_size=2, dilation=1)
        self.conv2 = nn.Conv1d(channels[0], channels[1], kernel_size=2, dilation=2)
        self.head = nn.Sequential(
            nn.Linear(channels[1] * LOOKBACK, 64), nn.LeakyReLU(0.1), nn.Dropout(0.3), nn.Linear(64, 1)
        )
    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = nn.functional.pad(x, (1, 0))  # causal pad
        x = nn.functional.relu(self.conv1(x))
        x = nn.functional.pad(x, (2, 0))  # causal pad
        x = nn.functional.relu(self.conv2(x))
        return self.head(x.reshape(x.shape[0], -1)).squeeze(-1)

# Model 8: Residual 1D Convolutional Network (ResNet-1D)
class JointResNet1DSniper(nn.Module):
    def __init__(self, feat_dim=SUMMARY_FEATS, channels=64):
        super().__init__()
        self.input_conv = nn.Conv1d(feat_dim, channels, kernel_size=1)
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.head = nn.Sequential(
            nn.Linear(channels * LOOKBACK, 64), nn.LeakyReLU(0.1), nn.Dropout(0.3), nn.Linear(64, 1)
        )
    def forward(self, x):
        x = x.permute(0, 2, 1)
        x_proj = self.input_conv(x)
        residual = x_proj
        x = nn.functional.relu(self.conv1(x_proj))
        x = self.conv2(x)
        x = nn.functional.relu(x + residual)
        return self.head(x.reshape(x.shape[0], -1)).squeeze(-1)

# Model 9: LSTM with Bahdanau Self-Attention
class JointAttentionLSTMSniper(nn.Module):
    def __init__(self, feat_dim=SUMMARY_FEATS, hidden=128):
        super().__init__()
        self.lstm = nn.LSTM(feat_dim, hidden, num_layers=1, batch_first=True)
        self.attn_w = nn.Linear(hidden, hidden)
        self.attn_v = nn.Linear(hidden, 1, bias=False)
        self.head = nn.Sequential(
            nn.Linear(hidden, 64), nn.LeakyReLU(0.1), nn.Dropout(0.3), nn.Linear(64, 1)
        )
    def forward(self, x):
        out, _ = self.lstm(x)
        attn_scores = torch.tanh(self.attn_w(out))
        attn_weights = torch.softmax(self.attn_v(attn_scores), dim=1)
        context = torch.sum(out * attn_weights, dim=1)
        return self.head(context).squeeze(-1)

# Model 10: GRU with Bahdanau Self-Attention
class JointAttentionGRUSniper(nn.Module):
    def __init__(self, feat_dim=SUMMARY_FEATS, hidden=128):
        super().__init__()
        self.gru = nn.GRU(feat_dim, hidden, num_layers=1, batch_first=True)
        self.attn_w = nn.Linear(hidden, hidden)
        self.attn_v = nn.Linear(hidden, 1, bias=False)
        self.head = nn.Sequential(
            nn.Linear(hidden, 64), nn.LeakyReLU(0.1), nn.Dropout(0.3), nn.Linear(64, 1)
        )
    def forward(self, x):
        out, _ = self.gru(x)
        attn_scores = torch.tanh(self.attn_w(out))
        attn_weights = torch.softmax(self.attn_v(attn_scores), dim=1)
        context = torch.sum(out * attn_weights, dim=1)
        return self.head(context).squeeze(-1)

# ── VOTING & PREDICTION ENGINE (26-MODEL GRAND COUNCIL) ─────────────

COUNCIL_SIZE = 26  # Total number of voting models in the council (excluding Anomaly Shield)

def get_model_votes(
    X_chunk, X_chunk_flat,
    gru1_model, gru2_model, gru3_model,
    lstm1_model, lstm2_model,
    mlp1_model, mlp2_model,
    bilstm1_model, bilstm2_model,
    cnn1d_1_model, cnn1d_2_model,
    trans1_model, trans2_model, trans3_model,
    tcn1_model, tcn2_model,
    resnet1_model, resnet2_model,
    att_lstm1_model, att_lstm2_model,
    att_gru1_model, att_gru2_model, att_gru3_model,
    xgb_model, lgb_model, cb_model,
    device
):
    n = len(X_chunk)
    bx = torch.FloatTensor(X_chunk).to(device)
    
    # Thresholds for Calibrated/Abstain Voting (Optimized for financial prediction scales)
    prob_upper = 0.51
    prob_lower = 0.49
    reg_thresh  = 0.015
    
    def prob_to_vote(probs):
        votes = np.full(len(probs), -1, dtype=np.int32)
        votes[probs >= prob_upper] = 1
        votes[probs <= prob_lower] = 0
        return votes

    def reg_to_vote(preds):
        votes = np.full(len(preds), -1, dtype=np.int32)
        votes[preds >= reg_thresh]  = 1
        votes[preds <= -reg_thresh] = 0
        return votes

    # ── DEEP LEARNING (23 models) ──────────────────────────────────────
    with torch.no_grad():
        # 1. gru1
        gru1_model.eval()
        gru1_votes = reg_to_vote(gru1_model(bx).cpu().numpy())
        
        # 2. gru2
        gru2_model.eval()
        gru2_votes = reg_to_vote(gru2_model(bx).cpu().numpy())
        
        # 3. gru3 (classification)
        gru3_model.eval()
        gru3_probs = 1.0 / (1.0 + np.exp(-gru3_model(bx).cpu().numpy()))
        gru3_votes = prob_to_vote(gru3_probs)
        
        # 4. lstm1
        lstm1_model.eval()
        lstm1_votes = reg_to_vote(lstm1_model(bx).cpu().numpy())
        
        # 5. lstm2 (classification)
        lstm2_model.eval()
        lstm2_probs = 1.0 / (1.0 + np.exp(-lstm2_model(bx).cpu().numpy()))
        lstm2_votes = prob_to_vote(lstm2_probs)
        
        # 6. mlp1 (classification)
        mlp1_model.eval()
        mlp1_probs = 1.0 / (1.0 + np.exp(-mlp1_model(bx).cpu().numpy()))
        mlp1_votes = prob_to_vote(mlp1_probs)
        
        # 7. mlp2
        mlp2_model.eval()
        mlp2_votes = reg_to_vote(mlp2_model(bx).cpu().numpy())
        
        # 8. bilstm1
        bilstm1_model.eval()
        bilstm1_votes = reg_to_vote(bilstm1_model(bx).cpu().numpy())
        
        # 9. bilstm2 (classification)
        bilstm2_model.eval()
        bilstm2_probs = 1.0 / (1.0 + np.exp(-bilstm2_model(bx).cpu().numpy()))
        bilstm2_votes = prob_to_vote(bilstm2_probs)
        
        # 10. cnn1d_1
        cnn1d_1_model.eval()
        cnn1d_1_votes = reg_to_vote(cnn1d_1_model(bx).cpu().numpy())
        
        # 11. cnn1d_2 (classification)
        cnn1d_2_model.eval()
        cnn1d_2_probs = 1.0 / (1.0 + np.exp(-cnn1d_2_model(bx).cpu().numpy()))
        cnn1d_2_votes = prob_to_vote(cnn1d_2_probs)
        
        # 12. trans1
        trans1_model.eval()
        trans1_votes = reg_to_vote(trans1_model(bx).cpu().numpy())
        
        # 13. trans2 (classification)
        trans2_model.eval()
        trans2_probs = 1.0 / (1.0 + np.exp(-trans2_model(bx).cpu().numpy()))
        trans2_votes = prob_to_vote(trans2_probs)
        
        # 14. trans3
        trans3_model.eval()
        trans3_votes = reg_to_vote(trans3_model(bx).cpu().numpy())
        
        # 15. tcn1
        tcn1_model.eval()
        tcn1_votes = reg_to_vote(tcn1_model(bx).cpu().numpy())
        
        # 16. tcn2 (classification)
        tcn2_model.eval()
        tcn2_probs = 1.0 / (1.0 + np.exp(-tcn2_model(bx).cpu().numpy()))
        tcn2_votes = prob_to_vote(tcn2_probs)
        
        # 17. resnet1
        resnet1_model.eval()
        resnet1_votes = reg_to_vote(resnet1_model(bx).cpu().numpy())
        
        # 18. resnet2 (classification)
        resnet2_model.eval()
        resnet2_probs = 1.0 / (1.0 + np.exp(-resnet2_model(bx).cpu().numpy()))
        resnet2_votes = prob_to_vote(resnet2_probs)
        
        # 19. att_lstm1
        att_lstm1_model.eval()
        att_lstm1_votes = reg_to_vote(att_lstm1_model(bx).cpu().numpy())
        
        # 20. att_lstm2 (classification)
        att_lstm2_model.eval()
        att_lstm2_probs = 1.0 / (1.0 + np.exp(-att_lstm2_model(bx).cpu().numpy()))
        att_lstm2_votes = prob_to_vote(att_lstm2_probs)
        
        # 21. att_gru1
        att_gru1_model.eval()
        att_gru1_votes = reg_to_vote(att_gru1_model(bx).cpu().numpy())
        
        # 22. att_gru2 (classification)
        att_gru2_model.eval()
        att_gru2_probs = 1.0 / (1.0 + np.exp(-att_gru2_model(bx).cpu().numpy()))
        att_gru2_votes = prob_to_vote(att_gru2_probs)
        
        # 23. att_gru3
        att_gru3_model.eval()
        att_gru3_votes = reg_to_vote(att_gru3_model(bx).cpu().numpy())

    # ── GRADIENT BOOSTING (3 models) ─────────────────────────────────
    # 24. XGBoost (GPU)
    xgb_votes = prob_to_vote(xgb_model.predict(xgb.DMatrix(X_chunk_flat)))
    # 25. LightGBM (GPU/CPU fallback)
    lgb_votes  = prob_to_vote(lgb_model.predict_proba(X_chunk_flat)[:, 1])
    # 26. CatBoost (GPU)
    cb_votes   = prob_to_vote(cb_model.predict_proba(X_chunk_flat)[:, 1])

    votes_matrix = np.vstack([
        gru1_votes, gru2_votes, gru3_votes,
        lstm1_votes, lstm2_votes,
        mlp1_votes, mlp2_votes,
        bilstm1_votes, bilstm2_votes,
        cnn1d_1_votes, cnn1d_2_votes,
        trans1_votes, trans2_votes, trans3_votes,
        tcn1_votes, tcn2_votes,
        resnet1_votes, resnet2_votes,
        att_lstm1_votes, att_lstm2_votes,
        att_gru1_votes, att_gru2_votes, att_gru3_votes,
        xgb_votes, lgb_votes, cb_votes
    ])  # Shape: (26, n)
    
    return votes_matrix

# ── RUN PIPELINE ──────────────────────────────────────────────────

def run_pipeline():
    print("🚀 INITIALIZING THE 9-MODEL COUNCIL SNIPER ARCHITECTURE (WISDOM OF CROWDS)", flush=True)
    device_xgb = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"   -> Hardware Check | PyTorch: {DEVICE.type.upper()} | XGBoost: {device_xgb.upper()}", flush=True)
    
    csvs = []
    for root, dirs, files in os.walk('/kaggle/input'):
        for f in files:
            if f.endswith('.csv'): csvs.append(os.path.join(root, f))
    csvs = sorted(csvs)
    if not csvs:
        test_file = '/Users/admin/Downloads/forx/EURUSD_V3_PART_5.csv'
        if os.path.exists(test_file):
            csvs = [test_file, test_file]
        else:
            print("No CSVs found.")
            return
            
    train_files = csvs[:-1]
    exam_file = csvs[-1]
    
    print(f"\n📂 Loading {len(train_files)} Historical Train Files...", flush=True)
    X_tr_list, Y_tr_list = [], []
    for tf in train_files:
        print(f"   -> Extracting Features: {tf}", flush=True)
        X_sub, Y_sub, _ = build_dataset(tf)
        X_tr_list.append(X_sub)
        Y_tr_list.append(Y_sub)
        gc.collect()
        
    X_tr = np.concatenate(X_tr_list, axis=0)
    Y_tr = np.concatenate(Y_tr_list, axis=0)
    del X_tr_list, Y_tr_list; gc.collect()
    
    print(f"📂 Loading Live Unseen Data: {exam_file}", flush=True)
    X_ex, Y_ex, T_ex = build_dataset(exam_file)
    
    x_scaler = StandardScaler()
    X_tr = x_scaler.fit_transform(X_tr.reshape(-1, SUMMARY_FEATS)).reshape(X_tr.shape)
    X_ex = x_scaler.transform(X_ex.reshape(-1, SUMMARY_FEATS)).reshape(X_ex.shape)
    
    y_mean, y_std = Y_tr.mean(), Y_tr.std()
    Y_tr_s = (Y_tr - y_mean) / (y_std + 1e-8)
    Y_ex_s = (Y_ex - y_mean) / (y_std + 1e-8)
    
    Y_tr_bin = (Y_tr > 0).astype(int)
    Y_ex_bin = (Y_ex > 0).astype(int)
    
    # ── Loss Functions ──────────────────────────────────────────────────────────
    # SmoothL1Loss (Huber) for regression: fixes the ~1.0 loss stuck problem
    # BCEWithLogitsLoss for classification: numerically stable sigmoid + BCE
    criterion_huber = nn.SmoothL1Loss()       # Regression models (replaces MSELoss)
    criterion_bce   = nn.BCEWithLogitsLoss()  # Classification models
    EPOCHS_DL = 60  # Increased from 40 to 60 for better convergence

    # ── Helper: Train ONE deep learning model independently ─────────────────────
    def train_one_dl_model(model, optimizer, loss_fn, X_data, Y_target, epochs, name, is_regression=True):
        """
        Train a single PyTorch model completely independently.
        Features:
          - CosineAnnealing LR Scheduler (prevents plateau)
          - Early Stopping (patience=12, saves GPU time)
          - Gradient Clipping (prevents exploding gradients)
          - torch.cuda.synchronize() (fixes mixed/interleaved print logs)
        """
        print(f"\n   🔹 Training {name} ({epochs} epochs, LR Scheduler + Early Stop)...", flush=True)
        ds     = TensorDataset(torch.FloatTensor(X_data), torch.FloatTensor(Y_target))
        loader = DataLoader(ds, batch_size=512, shuffle=True, pin_memory=True)

        # CosineAnnealing reduces LR smoothly from initial → 0 over all epochs
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

        best_loss    = float('inf')
        patience     = 12       # Stop if no improvement for 12 epochs
        no_improve   = 0
        best_weights = None

        t0 = time.time()
        for epoch in range(epochs):
            model.train()
            total_loss = 0.0
            for bx, by in loader:
                bx, by = bx.to(DEVICE), by.to(DEVICE)
                optimizer.zero_grad()
                out  = model(bx)
                loss = loss_fn(out, by)
                loss.backward()
                # Gradient clipping: prevents exploding gradients in RNNs/Transformers
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                total_loss += loss.item()

            scheduler.step()
            avg_loss = total_loss / len(loader)

            # Early Stopping logic
            if avg_loss < best_loss - 1e-5:
                best_loss    = avg_loss
                no_improve   = 0
                # Save best weights (in-memory, no disk IO)
                best_weights = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                no_improve += 1

            # Print progress every 10 epochs or on first/last epoch
            if (epoch + 1) % 10 == 0 or epoch == 0 or epoch == epochs - 1 or no_improve >= patience:
                cur_lr  = scheduler.get_last_lr()[0]
                elapsed = time.time() - t0
                # Force GPU to finish before printing (fixes mixed log problem)
                if DEVICE.type == 'cuda':
                    torch.cuda.synchronize()
                print(f"      Epoch {epoch+1:02d}/{epochs} | Loss: {avg_loss:.5f} | Best: {best_loss:.5f} | LR: {cur_lr:.2e} | {elapsed:.1f}s", flush=True)
                t0 = time.time()

            if no_improve >= patience:
                print(f"      ⏹️  Early stop at epoch {epoch+1} (no improvement for {patience} epochs)", flush=True)
                break

        # Restore best weights before returning
        if best_weights is not None:
            model.load_state_dict(best_weights)
        model.eval()
        print(f"   ✅ {name} done! Best Loss: {best_loss:.5f}", flush=True)

    # ─── PHASE 1: DEEP LEARNING (23 models) ──────────────────────────────────────
    print("\n🧠 PHASE 1: TRAINING 23 DEEP LEARNING MODELS INDEPENDENTLY (100% GPU)", flush=True)
    print("=" * 65, flush=True)

    # ─────────────────────────────────────────────────────────────────────────────
    # REGRESSION MODELS  → criterion_huber (SmoothL1Loss)
    # CLASSIFICATION MODELS → criterion_bce  (BCEWithLogitsLoss)
    # Each model: unique seed + unique hidden size → maximum diversity in votes
    # ─────────────────────────────────────────────────────────────────────────────

    # 1. GRU-1 (Regression | hidden=256 | lr=1e-4)
    torch.manual_seed(42)
    gru1_model = JointGRUSniper(hidden=256).to(DEVICE)
    opt_gru1   = optim.Adam(gru1_model.parameters(), lr=1e-4, weight_decay=1e-3)
    train_one_dl_model(gru1_model, opt_gru1, criterion_huber, X_tr, Y_tr_s, EPOCHS_DL, "GRU-1 (Model 1/23)", is_regression=True)

    # 2. GRU-2 (Regression | hidden=128 | lr=2e-4)
    torch.manual_seed(101)
    gru2_model = JointGRUSniper(hidden=128).to(DEVICE)
    opt_gru2   = optim.Adam(gru2_model.parameters(), lr=2e-4, weight_decay=1e-3)
    train_one_dl_model(gru2_model, opt_gru2, criterion_huber, X_tr, Y_tr_s, EPOCHS_DL, "GRU-2 (Model 2/23)", is_regression=True)

    # 3. GRU-3 (Classification | hidden=64 | lr=1e-4)
    torch.manual_seed(202)
    gru3_model = JointGRUSniper(hidden=64).to(DEVICE)
    opt_gru3   = optim.Adam(gru3_model.parameters(), lr=1e-4, weight_decay=1e-4)
    train_one_dl_model(gru3_model, opt_gru3, criterion_bce, X_tr, Y_tr_bin.astype(np.float32), EPOCHS_DL, "GRU-3 (Model 3/23)", is_regression=False)

    # 4. LSTM-1 (Regression | hidden=256 | lr=1e-4)
    torch.manual_seed(42)
    lstm1_model = JointLSTMSniper(hidden=256).to(DEVICE)
    opt_lstm1   = optim.Adam(lstm1_model.parameters(), lr=1e-4, weight_decay=1e-3)
    train_one_dl_model(lstm1_model, opt_lstm1, criterion_huber, X_tr, Y_tr_s, EPOCHS_DL, "LSTM-1 (Model 4/23)", is_regression=True)

    # 5. LSTM-2 (Classification | hidden=128 | lr=2e-4)
    torch.manual_seed(101)
    lstm2_model = JointLSTMSniper(hidden=128).to(DEVICE)
    opt_lstm2   = optim.Adam(lstm2_model.parameters(), lr=2e-4, weight_decay=1e-4)
    train_one_dl_model(lstm2_model, opt_lstm2, criterion_bce, X_tr, Y_tr_bin.astype(np.float32), EPOCHS_DL, "LSTM-2 (Model 5/23)", is_regression=False)

    # 6. MLP-1 (Classification | hidden=256 | lr=1e-4)
    torch.manual_seed(42)
    mlp1_model = JointMLPSniper(hidden=256).to(DEVICE)
    opt_mlp1   = optim.Adam(mlp1_model.parameters(), lr=1e-4, weight_decay=1e-3)
    train_one_dl_model(mlp1_model, opt_mlp1, criterion_bce, X_tr, Y_tr_bin.astype(np.float32), EPOCHS_DL, "MLP-1 (Model 6/23)", is_regression=False)

    # 7. MLP-2 (Regression | hidden=128 | lr=2e-4)
    torch.manual_seed(101)
    mlp2_model = JointMLPSniper(hidden=128).to(DEVICE)
    opt_mlp2   = optim.Adam(mlp2_model.parameters(), lr=2e-4, weight_decay=1e-3)
    train_one_dl_model(mlp2_model, opt_mlp2, criterion_huber, X_tr, Y_tr_s, EPOCHS_DL, "MLP-2 (Model 7/23)", is_regression=True)

    # 8. BiLSTM-1 (Regression | hidden=128 | lr=1e-4)
    torch.manual_seed(42)
    bilstm1_model = JointBiLSTMSniper(hidden=128).to(DEVICE)
    opt_bilstm1   = optim.Adam(bilstm1_model.parameters(), lr=1e-4, weight_decay=1e-3)
    train_one_dl_model(bilstm1_model, opt_bilstm1, criterion_huber, X_tr, Y_tr_s, EPOCHS_DL, "BiLSTM-1 (Model 8/23)", is_regression=True)

    # 9. BiLSTM-2 (Classification | hidden=64 | lr=2e-4)
    torch.manual_seed(101)
    bilstm2_model = JointBiLSTMSniper(hidden=64).to(DEVICE)
    opt_bilstm2   = optim.Adam(bilstm2_model.parameters(), lr=2e-4, weight_decay=1e-4)
    train_one_dl_model(bilstm2_model, opt_bilstm2, criterion_bce, X_tr, Y_tr_bin.astype(np.float32), EPOCHS_DL, "BiLSTM-2 (Model 9/23)", is_regression=False)

    # 10. CNN1D-1 (Regression | lr=1e-4)
    torch.manual_seed(42)
    cnn1d_1_model = JointCNN1DSniper().to(DEVICE)
    opt_cnn1d_1   = optim.Adam(cnn1d_1_model.parameters(), lr=1e-4, weight_decay=1e-3)
    train_one_dl_model(cnn1d_1_model, opt_cnn1d_1, criterion_huber, X_tr, Y_tr_s, EPOCHS_DL, "CNN1D-1 (Model 10/23)", is_regression=True)

    # 11. CNN1D-2 (Classification | lr=2e-4)
    torch.manual_seed(101)
    cnn1d_2_model = JointCNN1DSniper().to(DEVICE)
    opt_cnn1d_2   = optim.Adam(cnn1d_2_model.parameters(), lr=2e-4, weight_decay=1e-4)
    train_one_dl_model(cnn1d_2_model, opt_cnn1d_2, criterion_bce, X_tr, Y_tr_bin.astype(np.float32), EPOCHS_DL, "CNN1D-2 (Model 11/23)", is_regression=False)

    # 12. Transformer-1 (Regression | hidden=128 | lr=1e-4)
    torch.manual_seed(42)
    trans1_model = JointTransformerSniper(hidden=128).to(DEVICE)
    opt_trans1   = optim.Adam(trans1_model.parameters(), lr=1e-4, weight_decay=1e-3)
    train_one_dl_model(trans1_model, opt_trans1, criterion_huber, X_tr, Y_tr_s, EPOCHS_DL, "Transformer-1 (Model 12/23)", is_regression=True)

    # 13. Transformer-2 (Classification | hidden=64 | lr=2e-4)
    torch.manual_seed(101)
    trans2_model = JointTransformerSniper(hidden=64).to(DEVICE)
    opt_trans2   = optim.Adam(trans2_model.parameters(), lr=2e-4, weight_decay=1e-4)
    train_one_dl_model(trans2_model, opt_trans2, criterion_bce, X_tr, Y_tr_bin.astype(np.float32), EPOCHS_DL, "Transformer-2 (Model 13/23)", is_regression=False)

    # 14. Transformer-3 (Regression | hidden=128 | nhead=2 | lr=1e-4)
    torch.manual_seed(202)
    trans3_model = JointTransformerSniper(hidden=128, nhead=2).to(DEVICE)
    opt_trans3   = optim.Adam(trans3_model.parameters(), lr=1e-4, weight_decay=1e-3)
    train_one_dl_model(trans3_model, opt_trans3, criterion_huber, X_tr, Y_tr_s, EPOCHS_DL, "Transformer-3 (Model 14/23)", is_regression=True)

    # 15. TCN-1 (Regression | channels=[64,32] | lr=1e-4)
    torch.manual_seed(42)
    tcn1_model = JointTCNSniper(channels=[64, 32]).to(DEVICE)
    opt_tcn1   = optim.Adam(tcn1_model.parameters(), lr=1e-4, weight_decay=1e-3)
    train_one_dl_model(tcn1_model, opt_tcn1, criterion_huber, X_tr, Y_tr_s, EPOCHS_DL, "TCN-1 (Model 15/23)", is_regression=True)

    # 16. TCN-2 (Classification | channels=[128,64] | lr=2e-4)
    torch.manual_seed(101)
    tcn2_model = JointTCNSniper(channels=[128, 64]).to(DEVICE)
    opt_tcn2   = optim.Adam(tcn2_model.parameters(), lr=2e-4, weight_decay=1e-4)
    train_one_dl_model(tcn2_model, opt_tcn2, criterion_bce, X_tr, Y_tr_bin.astype(np.float32), EPOCHS_DL, "TCN-2 (Model 16/23)", is_regression=False)

    # 17. ResNet-1 (Regression | channels=64 | lr=1e-4)
    torch.manual_seed(42)
    resnet1_model = JointResNet1DSniper(channels=64).to(DEVICE)
    opt_resnet1   = optim.Adam(resnet1_model.parameters(), lr=1e-4, weight_decay=1e-3)
    train_one_dl_model(resnet1_model, opt_resnet1, criterion_huber, X_tr, Y_tr_s, EPOCHS_DL, "ResNet-1 (Model 17/23)", is_regression=True)

    # 18. ResNet-2 (Classification | channels=128 | lr=2e-4)
    torch.manual_seed(101)
    resnet2_model = JointResNet1DSniper(channels=128).to(DEVICE)
    opt_resnet2   = optim.Adam(resnet2_model.parameters(), lr=2e-4, weight_decay=1e-4)
    train_one_dl_model(resnet2_model, opt_resnet2, criterion_bce, X_tr, Y_tr_bin.astype(np.float32), EPOCHS_DL, "ResNet-2 (Model 18/23)", is_regression=False)

    # 19. AttentionLSTM-1 (Regression | hidden=128 | lr=1e-4)
    torch.manual_seed(42)
    att_lstm1_model = JointAttentionLSTMSniper(hidden=128).to(DEVICE)
    opt_att_lstm1   = optim.Adam(att_lstm1_model.parameters(), lr=1e-4, weight_decay=1e-3)
    train_one_dl_model(att_lstm1_model, opt_att_lstm1, criterion_huber, X_tr, Y_tr_s, EPOCHS_DL, "AttentionLSTM-1 (Model 19/23)", is_regression=True)

    # 20. AttentionLSTM-2 (Classification | hidden=64 | lr=2e-4)
    torch.manual_seed(101)
    att_lstm2_model = JointAttentionLSTMSniper(hidden=64).to(DEVICE)
    opt_att_lstm2   = optim.Adam(att_lstm2_model.parameters(), lr=2e-4, weight_decay=1e-4)
    train_one_dl_model(att_lstm2_model, opt_att_lstm2, criterion_bce, X_tr, Y_tr_bin.astype(np.float32), EPOCHS_DL, "AttentionLSTM-2 (Model 20/23)", is_regression=False)

    # 21. AttentionGRU-1 (Regression | hidden=128 | lr=1e-4)
    torch.manual_seed(42)
    att_gru1_model = JointAttentionGRUSniper(hidden=128).to(DEVICE)
    opt_att_gru1   = optim.Adam(att_gru1_model.parameters(), lr=1e-4, weight_decay=1e-3)
    train_one_dl_model(att_gru1_model, opt_att_gru1, criterion_huber, X_tr, Y_tr_s, EPOCHS_DL, "AttentionGRU-1 (Model 21/23)", is_regression=True)

    # 22. AttentionGRU-2 (Classification | hidden=64 | lr=2e-4)
    torch.manual_seed(101)
    att_gru2_model = JointAttentionGRUSniper(hidden=64).to(DEVICE)
    opt_att_gru2   = optim.Adam(att_gru2_model.parameters(), lr=2e-4, weight_decay=1e-4)
    train_one_dl_model(att_gru2_model, opt_att_gru2, criterion_bce, X_tr, Y_tr_bin.astype(np.float32), EPOCHS_DL, "AttentionGRU-2 (Model 22/23)", is_regression=False)

    # 23. AttentionGRU-3 (Regression | hidden=128 | lr=1e-4 | different seed)
    torch.manual_seed(202)
    att_gru3_model = JointAttentionGRUSniper(hidden=128).to(DEVICE)
    opt_att_gru3   = optim.Adam(att_gru3_model.parameters(), lr=1e-4, weight_decay=1e-3)
    train_one_dl_model(att_gru3_model, opt_att_gru3, criterion_huber, X_tr, Y_tr_s, EPOCHS_DL, "AttentionGRU-3 (Model 23/23)", is_regression=True)

    print("\n✅ ALL 23 DEEP LEARNING MODELS TRAINED INDEPENDENTLY ON GPU!", flush=True)

    X_tr_flat = X_tr.reshape(X_tr.shape[0], -1)
    print(f"   -> Flat feature shape: {X_tr_flat.shape}", flush=True)

    # ─── PHASE 2: GRADIENT BOOSTING MODELS (3 models) ───────────────────────────
    print("\n🌲 PHASE 2: TRAINING GRADIENT BOOSTING MODELS (XGB, LGB, CatBoost)...", flush=True)

    t0 = time.time()
    device_xgb = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtrain = xgb.DMatrix(X_tr_flat, label=Y_tr_bin)
    xgb_model = xgb.train({
        'objective': 'binary:logistic', 'eval_metric': 'logloss',
        'max_depth': 3, 'learning_rate': 0.05, 'tree_method': 'hist', 'device': device_xgb,
        'subsample': 0.6, 'colsample_bytree': 0.6, 'reg_alpha': 2.0,
        'reg_lambda': 15.0, 'min_child_weight': 10.0
    }, dtrain, num_boost_round=100)
    print(f"   -> XGBoost trained on GPU! ({time.time()-t0:.1f}s)", flush=True)

    t0 = time.time()
    if HAS_LGB:
        if torch.cuda.is_available():
            try:
                lgb_model = lgb.LGBMClassifier(n_estimators=100, max_depth=3, num_leaves=8, learning_rate=0.05,
                    reg_alpha=2.0, reg_lambda=15.0, min_child_samples=30, random_state=42, device='gpu', verbose=-1)
                lgb_model.fit(X_tr_flat, Y_tr_bin)
                print(f"   -> LightGBM trained on GPU! ({time.time()-t0:.1f}s)", flush=True)
            except Exception as e:
                t0 = time.time()
                lgb_model = lgb.LGBMClassifier(n_estimators=100, max_depth=3, num_leaves=8, learning_rate=0.05,
                    reg_alpha=2.0, reg_lambda=15.0, min_child_samples=30, random_state=42, device='cpu', verbose=-1)
                lgb_model.fit(X_tr_flat, Y_tr_bin)
                print(f"   -> LightGBM GPU failed, trained on CPU! ({time.time()-t0:.1f}s)", flush=True)
        else:
            lgb_model = lgb.LGBMClassifier(n_estimators=100, max_depth=3, num_leaves=8, learning_rate=0.05,
                reg_alpha=2.0, reg_lambda=15.0, min_child_samples=30, random_state=42, device='cpu', verbose=-1)
            lgb_model.fit(X_tr_flat, Y_tr_bin)
            print(f"   -> LightGBM trained on CPU! ({time.time()-t0:.1f}s)", flush=True)
    else:
        lgb_model = HistGradientBoostingClassifier(max_iter=100, max_depth=3, learning_rate=0.05,
            l2_regularization=5.0, min_samples_leaf=30, random_state=42)
        lgb_model.fit(X_tr_flat, Y_tr_bin)
        print(f"   -> HistGradientBoostingClassifier (LightGBM fallback) trained! ({time.time()-t0:.1f}s)", flush=True)

    t0 = time.time()
    if HAS_CB:
        task_type_cb = 'GPU' if torch.cuda.is_available() else 'CPU'
        cb_model = cb.CatBoostClassifier(iterations=100, depth=3, learning_rate=0.05,
            l2_leaf_reg=15.0, random_seed=42, task_type=task_type_cb, verbose=0)
    else:
        cb_model = HistGradientBoostingClassifier(max_iter=100, max_depth=3, learning_rate=0.05,
            l2_regularization=15.0, min_samples_leaf=30, random_state=42)
    cb_model.fit(X_tr_flat, Y_tr_bin)
    print(f"   -> CatBoost trained on GPU! ({time.time()-t0:.1f}s)", flush=True)

    # ─── ANOMALY SHIELD: Isolation Forest ────────────────────────────────────────
    print("\n🛡️ TRAINING ANOMALY SHIELD (ISOLATION FOREST)...", flush=True)
    t0 = time.time()
    shield_model = IsolationForest(contamination=0.03, random_state=42, n_jobs=-1)
    shield_model.fit(X_tr_flat)
    print(f"   -> Anomaly Shield trained! ({time.time()-t0:.1f}s)", flush=True)

    print("\n" + "=" * 65, flush=True)
    print("✅ ALL 26 GPU MODELS + ANOMALY SHIELD TRAINED SUCCESSFULLY!", flush=True)
    print("=" * 65, flush=True)


 
    # ─── THE ULTIMATE COUNCIL PREDICTIONS (LIVE MARKET SIMULATION) ──────────────
    print("\n🔥 RUNNING 26-MODEL GRAND COUNCIL PREDICTIONS (LIVE MARKET SIMULATION) 🔥", flush=True)
    
    # 1. Predict all unseen validation candles in one go
    X_ex_flat = X_ex.reshape(X_ex.shape[0], -1)
    votes_matrix = get_model_votes(
        X_ex, X_ex_flat,
        gru1_model, gru2_model, gru3_model,
        lstm1_model, lstm2_model,
        mlp1_model, mlp2_model,
        bilstm1_model, bilstm2_model,
        cnn1d_1_model, cnn1d_2_model,
        trans1_model, trans2_model, trans3_model,
        tcn1_model, tcn2_model,
        resnet1_model, resnet2_model,
        att_lstm1_model, att_lstm2_model,
        att_gru1_model, att_gru2_model, att_gru3_model,
        xgb_model, lgb_model, cb_model,
        DEVICE
    )
    
    # 2. Predict anomalies using Anomaly Shield
    is_anomaly = shield_model.predict(X_ex_flat)  # 1: Normal, -1: Anomaly
    
    correct_count = 0
    wrong_count   = 0
    blocked_count = 0
    skipped_count = 0
    
    val_confs = []
    val_preds = []
    val_active = []
    val_anoms = []
    
    # Save the detailed chronological prediction report to a text file
    txt_out = 'council_nine_report.txt'
    with open(txt_out, 'w', encoding='utf-8') as f_out:
        f_out.write("🔍 DETAILED CHRONOLOGICAL REPORT — 26-MODEL COUNCIL ENSEMBLE WITH ANOMALY SHIELD\n")
        f_out.write("Time             | Actual Pips | Pred Dir | Conf % | Consensus | Match/Wrong / Shield Status\n")
        f_out.write("─"*95 + "\n")
        
        for j in range(len(X_ex)):
            actual_pips  = Y_ex[j]
            dt_str       = pd.to_datetime(T_ex[j]).strftime('%Y-%m-%d %H:%M')
            actual_dir   = Y_ex_bin[j]
            
            votes_j = votes_matrix[:, j]
            # Filter out abstained votes (-1)
            active_votes = votes_j[votes_j != -1]
            total_active = len(active_votes)
            
            # Anomaly Shield blocking logic
            if is_anomaly[j] == -1:
                blocked_count += 1
                confidence = 0.0
                consensus_votes = 0
                ok_str = "🛡️ BLOCKED"
                status_str = "Conf: 0.0% (ANOMALY BLOCKED)"
                pred_dir_str = "SKIP"
                is_correct = False
            else:
                # All candles with at least 1 active vote get a confidence score
                if total_active == 0:
                    # All 26 models abstained (very rare)
                    skipped_count += 1
                    confidence = 0.0
                    consensus_votes = 0
                    ok_str = "⚪ NO SIGNAL"
                    status_str = "Conf: 0.0% (All 26 abstained)"
                    pred_dir_str = "SKIP"
                    is_correct = False
                else:
                    votes_up = np.sum(active_votes == 1)
                    votes_dn = np.sum(active_votes == 0)
                    
                    is_up_pred = (votes_up >= votes_dn)
                    consensus_votes = votes_up if is_up_pred else votes_dn
                    confidence = (consensus_votes / float(COUNCIL_SIZE)) * 100.0
                    pred_dir_str = "UP" if is_up_pred else "DN"
                    
                    is_correct = (is_up_pred == actual_dir)
                    status_str = f"Conf: {confidence:.1f}% ({consensus_votes}/{COUNCIL_SIZE} voted)"
                    ok_str = "💯 MATCH" if is_correct else "🚨 WRONG"
                    if is_correct:
                        correct_count += 1
                    else:
                        wrong_count += 1
            
            # Write to file
            f_out.write(f"{dt_str} | {actual_pips:11.1f} | {pred_dir_str:8} | {confidence:6.1f}% | {consensus_votes}/{COUNCIL_SIZE}     | {ok_str}\n")
                
            # Store values for stats breakdown
            if total_active > 0:
                votes_up_raw = np.sum(active_votes == 1)
                votes_dn_raw = np.sum(active_votes == 0)
                is_up_raw = (votes_up_raw >= votes_dn_raw)
                raw_consensus = votes_up_raw if is_up_raw else votes_dn_raw
                raw_conf = (raw_consensus / float(COUNCIL_SIZE)) * 100.0
            else:
                raw_conf = 0.0
                
            val_confs.append(raw_conf)
            val_preds.append(pred_dir_str)
            val_active.append(total_active)
            val_anoms.append(is_anomaly[j])
            
            # To avoid flooding the screen, print only the last 20 candles as a proof table on terminal
            if j >= len(X_ex) - 20:
                if is_anomaly[j] == -1:
                    print(f"   🛡️ Candle {j+1} | {dt_str[-5:]} | Actual: {actual_pips:6.1f} | Pred: SKIP | {status_str} -> 🛡️ BLOCKED", flush=True)
                elif total_active == 0:
                    print(f"   ⚪ Candle {j+1} | {dt_str[-5:]} | Actual: {actual_pips:6.1f} | Pred: SKIP | {status_str} -> ⚪ NO SIGNAL", flush=True)
                else:
                    ok_icon = "✅" if is_correct else "❌"
                    match_label = "💯 MATCH" if is_correct else "🚨 WRONG"
                    print(f"   {ok_icon} Candle {j+1} | {dt_str[-5:]} | Actual: {actual_pips:6.1f} | Pred: {pred_dir_str} | {status_str} -> {match_label}", flush=True)

        # ─── CAMPAIGN SUMMARY CALCULATIONS ───
        total = len(X_ex)
        net_trades = correct_count + wrong_count
        raw_correct = np.sum([(val_preds[k] == "UP" and Y_ex_bin[k] == 1) or (val_preds[k] == "DN" and Y_ex_bin[k] == 0) for k in range(total)])
        raw_accuracy = (raw_correct / max(1, net_trades)) * 100.0
        net_acc = (100 * correct_count / net_trades) if net_trades > 0 else 0.0
        
        # Write summaries to file
        f_out.write("\n" + "="*80 + "\n")
        f_out.write("🏆 CAMPAIGN FINISHED SUMMARY\n")
        f_out.write("="*80 + "\n")
        f_out.write(f"   Total Candles Seen   : {total}\n")
        f_out.write(f"   🛡️ Anomalies Blocked : {blocked_count}\n")
        f_out.write(f"   🛡️ Abstained/Skipped : {skipped_count}\n")
        f_out.write(f"   💼 Net Trades Taken  : {net_trades}\n")
        f_out.write(f"   ✅ Correct Predictions: {correct_count}\n")
        f_out.write(f"   ❌ Wrong  Predictions : {wrong_count}\n")
        f_out.write(f"   📊 Net Accuracy       : {net_acc:.2f}%\n")
        f_out.write(f"   📊 Raw Accuracy       : {raw_accuracy:.2f}%\n")
        
        f_out.write("\n" + "="*80 + "\n")
        f_out.write("📊 ACCURACY BREAKDOWN BY COUNCIL CONSENSUS (SHIELD FILTERED)\n")
        f_out.write("="*80 + "\n")
        
        tiers = [
            ("100.0% Conf", lambda c: c == 100.0),
            ("85.0% - 99.9% Conf", lambda c: 85.0 <= c < 100.0),
            ("75.0% - 84.9% Conf", lambda c: 75.0 <= c < 85.0),
            ("65.0% - 74.9% Conf", lambda c: 65.0 <= c < 75.0),
            ("50.0% - 64.9% Conf", lambda c: 50.0 <= c < 65.0),
            ("40.0% - 49.9% Conf", lambda c: 40.0 <= c < 50.0),
            ("30.0% - 39.9% Conf", lambda c: 30.0 <= c < 40.0),
            ("20.0% - 29.9% Conf", lambda c: 20.0 <= c < 30.0),
            ("10.0% - 19.9% Conf", lambda c: 10.0 <= c < 20.0),
            ("< 10.0% Conf", lambda c: 0.0 < c < 10.0)
        ]
        
        for name, condition in tiers:
            # No val_active filter — user decides based on confidence
            raw_mask = np.array([condition(c) and c > 0 and val_anoms[k] != -1 for k, c in enumerate(val_confs)])
            total_raw = np.sum(raw_mask)
            
            net_mask = np.array([condition(c) and c > 0 and val_anoms[k] == 1 for k, c in enumerate(val_confs)])
            net_total = np.sum(net_mask)
            blocked_at_c = np.sum(raw_mask & (np.array(val_anoms) == -1))
            
            if total_raw > 0:
                raw_correct_at_c = np.sum([raw_mask[k] and ( (votes_matrix[:, k] == 1).sum() >= (votes_matrix[:, k] == 0).sum() ) == Y_ex_bin[k] for k in range(total)])
                raw_wrong = total_raw - raw_correct_at_c
                raw_acc = (raw_correct_at_c / total_raw) * 100.0
                
                if net_total > 0:
                    net_correct_at_c = np.sum([net_mask[k] and ( (votes_matrix[:, k] == 1).sum() >= (votes_matrix[:, k] == 0).sum() ) == Y_ex_bin[k] for k in range(total)])
                    net_wrong = net_total - net_correct_at_c
                    net_acc_tier = (net_correct_at_c / net_total) * 100.0
                    net_acc_str = f"{net_acc_tier:.2f}%"
                else:
                    net_correct_at_c = 0
                    net_wrong = 0
                    net_acc_str = "0.00% (No trades)"
                    
                f_out.write(f"🎯 {name}:\n")
                f_out.write(f"   ↳ RAW : Total={total_raw:4d} | Wins={raw_correct_at_c:4d} | Losses={raw_wrong:4d} | Accuracy={raw_acc:.2f}%\n")
                f_out.write(f"   ↳ NET : Total={net_total:4d} | Wins={net_correct_at_c:4d} | Losses={net_wrong:4d} | Accuracy={net_acc_str}  [Blocked {blocked_at_c} Anomalies] 🛡️\n")

        f_out.write("\n" + "="*80 + "\n")
        f_out.write("📈 CUMULATIVE PERFORMANCE BY MINIMUM CONFIDENCE THRESHOLD (SHIELD FILTERED)\n")
        f_out.write("="*80 + "\n")
        for thresh in [90.0, 80.0, 70.0, 60.0, 50.0, 40.0, 30.0, 20.0, 10.0]:
            # No val_active filter — user decides based on confidence
            raw_mask = np.array([c >= thresh and c > 0 and val_anoms[k] != -1 for k, c in enumerate(val_confs)])
            total_raw = np.sum(raw_mask)
            
            net_mask = np.array([c >= thresh and c > 0 and val_anoms[k] == 1 for k, c in enumerate(val_confs)])
            net_total = np.sum(net_mask)
            blocked_at_c = np.sum(raw_mask & (np.array(val_anoms) == -1))
            
            if total_raw > 0:
                raw_correct_at_c = np.sum([raw_mask[k] and ( (votes_matrix[:, k] == 1).sum() >= (votes_matrix[:, k] == 0).sum() ) == Y_ex_bin[k] for k in range(total)])
                raw_wrong = total_raw - raw_correct_at_c
                raw_acc = (raw_correct_at_c / total_raw) * 100.0
                
                if net_total > 0:
                    net_correct_at_c = np.sum([net_mask[k] and ( (votes_matrix[:, k] == 1).sum() >= (votes_matrix[:, k] == 0).sum() ) == Y_ex_bin[k] for k in range(total)])
                    net_wrong = net_total - net_correct_at_c
                    net_acc_tier = (net_correct_at_c / net_total) * 100.0
                    net_acc_str = f"{net_acc_tier:.2f}%"
                else:
                    net_correct_at_c = 0
                    net_wrong = 0
                    net_acc_str = "0.00% (No trades)"
                    
                f_out.write(f"🚀 Confidence >= {thresh:.1f}%:\n")
                f_out.write(f"   ↳ RAW : Total={total_raw:4d} | Wins={raw_correct_at_c:4d} | Losses={raw_wrong:4d} | Accuracy={raw_acc:.2f}%\n")
                f_out.write(f"   ↳ NET : Total={net_total:4d} | Wins={net_correct_at_c:4d} | Losses={net_wrong:4d} | Accuracy={net_acc_str}  [Blocked {blocked_at_c} Anomalies] 🛡️\n")

    # Print to console
    print("\n🏆 CAMPAIGN FINISHED!")
    print(f"   Total Candles Seen   : {total}")
    print(f"   🛡️ Anomalies Blocked : {blocked_count}")
    print(f"   🛡️ Abstained/Skipped : {skipped_count}")
    print(f"   💼 Net Trades Taken  : {net_trades}")
    print(f"   ✅ Correct Predictions: {correct_count}")
    print(f"   ❌ Wrong  Predictions : {wrong_count}")
    print(f"   📊 Net Accuracy       : {net_acc:.2f}%")
    print(f"   📊 Raw Accuracy (No Shield): {raw_accuracy:.2f}%")
    print(f"   📝 Detailed report saved to: {txt_out}")
    print(f"   ")
    
    print("📊 ACCURACY BREAKDOWN BY COUNCIL CONSENSUS (SHIELD FILTERED):")
    for name, condition in tiers:
        # No val_active filter — user decides based on confidence
        raw_mask = np.array([condition(c) and c > 0 and val_anoms[k] != -1 for k, c in enumerate(val_confs)])
        total_raw = np.sum(raw_mask)
        
        net_mask = np.array([condition(c) and c > 0 and val_anoms[k] == 1 for k, c in enumerate(val_confs)])
        net_total = np.sum(net_mask)
        blocked_at_c = np.sum(raw_mask & (np.array(val_anoms) == -1))
        
        if total_raw > 0:
            raw_correct_at_c = np.sum([raw_mask[k] and ( (votes_matrix[:, k] == 1).sum() >= (votes_matrix[:, k] == 0).sum() ) == Y_ex_bin[k] for k in range(total)])
            raw_wrong = total_raw - raw_correct_at_c
            raw_acc = (raw_correct_at_c / total_raw) * 100.0
            
            if net_total > 0:
                net_correct_at_c = np.sum([net_mask[k] and ( (votes_matrix[:, k] == 1).sum() >= (votes_matrix[:, k] == 0).sum() ) == Y_ex_bin[k] for k in range(total)])
                net_wrong = net_total - net_correct_at_c
                net_acc_tier = (net_correct_at_c / net_total) * 100.0
                net_acc_str = f"{net_acc_tier:.2f}%"
            else:
                net_correct_at_c = 0
                net_wrong = 0
                net_acc_str = "0.00% (No trades)"
                
            print(f"   🎯 {name}:")
            print(f"      ↳ RAW : Total={total_raw:4d} | Wins={raw_correct_at_c:4d} | Losses={raw_wrong:4d} | Accuracy={raw_acc:.2f}%")
            print(f"      ↳ NET : Total={net_total:4d} | Wins={net_correct_at_c:4d} | Losses={net_wrong:4d} | Accuracy={net_acc_str}  [Blocked {blocked_at_c} Anomalies] 🛡️")

    print(f"\n📊 CUMULATIVE PERFORMANCE BY MINIMUM CONFIDENCE THRESHOLD (SHIELD FILTERED):")
    for thresh in [90.0, 80.0, 70.0, 60.0, 50.0, 40.0, 30.0, 20.0, 10.0]:
        # No val_active filter — user decides based on confidence
        raw_mask = np.array([c >= thresh and c > 0 and val_anoms[k] != -1 for k, c in enumerate(val_confs)])
        total_raw = np.sum(raw_mask)
        
        net_mask = np.array([c >= thresh and c > 0 and val_anoms[k] == 1 for k, c in enumerate(val_confs)])
        net_total = np.sum(net_mask)
        blocked_at_c = np.sum(raw_mask & (np.array(val_anoms) == -1))
        
        if total_raw > 0:
            raw_correct_at_c = np.sum([raw_mask[k] and ( (votes_matrix[:, k] == 1).sum() >= (votes_matrix[:, k] == 0).sum() ) == Y_ex_bin[k] for k in range(total)])
            raw_wrong = total_raw - raw_correct_at_c
            raw_acc = (raw_correct_at_c / total_raw) * 100.0
            
            if net_total > 0:
                net_correct_at_c = np.sum([net_mask[k] and ( (votes_matrix[:, k] == 1).sum() >= (votes_matrix[:, k] == 0).sum() ) == Y_ex_bin[k] for k in range(total)])
                net_wrong = net_total - net_correct_at_c
                net_acc_tier = (net_correct_at_c / net_total) * 100.0
                net_acc_str = f"{net_acc_tier:.2f}%"
            else:
                net_correct_at_c = 0
                net_wrong = 0
                net_acc_str = "0.00% (No trades)"
                
            print(f"   🚀 Confidence >= {thresh:.1f}%:")
            print(f"      ↳ RAW : Total={total_raw:4d} | Wins={raw_correct_at_c:4d} | Losses={raw_wrong:4d} | Accuracy={raw_acc:.2f}%")
            print(f"      ↳ NET : Total={net_total:4d} | Wins={net_correct_at_c:4d} | Losses={net_wrong:4d} | Accuracy={net_acc_str}  [Blocked {blocked_at_c} Anomalies] 🛡️")
            
    print(f"   ")
    print(f"   💡 GRAND COUNCIL (26 Models) — Confidence Guide (YOU DECIDE):")
    print(f"   💡   100%  Conf = 26/26 agree  → PERFECT SIGNAL 🎯")
    print(f"   💡   >= 92% Conf = 24+/26 agree → ULTRA HIGH ✅")
    print(f"   💡   >= 84% Conf = 22+/26 agree → HIGH ✅")
    print(f"   💡   >= 76% Conf = 20+/26 agree → GOOD ✅")
    print(f"   💡   >= 65% Conf = 17+/26 agree → MODERATE")
    print(f"   💡   >= 50% Conf = 13+/26 agree → LOW (use with caution)")
    print(f"   💡   <  50% Conf                → VERY LOW (skip recommended)")
    print(f"   💡   🛡️ ANOMALY BLOCKED          → Always skip (Shield active)")

    # ─── SAVE THE FINAL LIVE-TRAINED 26-MODEL GRAND COUNCIL ─────────────────────
    print("\n💾 SAVING ALL 26 GRAND COUNCIL MODELS...")
    os.makedirs('council_twenty_seven', exist_ok=True)
    
    # Deep Learning Models (23)
    torch.save(gru1_model.state_dict(),     'council_twenty_seven/sniper_gru1.pth')
    torch.save(gru2_model.state_dict(),     'council_twenty_seven/sniper_gru2.pth')
    torch.save(gru3_model.state_dict(),     'council_twenty_seven/sniper_gru3.pth')
    torch.save(lstm1_model.state_dict(),    'council_twenty_seven/sniper_lstm1.pth')
    torch.save(lstm2_model.state_dict(),    'council_twenty_seven/sniper_lstm2.pth')
    torch.save(mlp1_model.state_dict(),     'council_twenty_seven/sniper_mlp1.pth')
    torch.save(mlp2_model.state_dict(),     'council_twenty_seven/sniper_mlp2.pth')
    torch.save(bilstm1_model.state_dict(),  'council_twenty_seven/sniper_bilstm1.pth')
    torch.save(bilstm2_model.state_dict(),  'council_twenty_seven/sniper_bilstm2.pth')
    torch.save(cnn1d_1_model.state_dict(),  'council_twenty_seven/sniper_cnn1d_1.pth')
    torch.save(cnn1d_2_model.state_dict(),  'council_twenty_seven/sniper_cnn1d_2.pth')
    torch.save(trans1_model.state_dict(),   'council_twenty_seven/sniper_trans1.pth')
    torch.save(trans2_model.state_dict(),   'council_twenty_seven/sniper_trans2.pth')
    torch.save(trans3_model.state_dict(),   'council_twenty_seven/sniper_trans3.pth')
    torch.save(tcn1_model.state_dict(),     'council_twenty_seven/sniper_tcn1.pth')
    torch.save(tcn2_model.state_dict(),     'council_twenty_seven/sniper_tcn2.pth')
    torch.save(resnet1_model.state_dict(),  'council_twenty_seven/sniper_resnet1.pth')
    torch.save(resnet2_model.state_dict(),  'council_twenty_seven/sniper_resnet2.pth')
    torch.save(att_lstm1_model.state_dict(),'council_twenty_seven/sniper_att_lstm1.pth')
    torch.save(att_lstm2_model.state_dict(),'council_twenty_seven/sniper_att_lstm2.pth')
    torch.save(att_gru1_model.state_dict(), 'council_twenty_seven/sniper_att_gru1.pth')
    torch.save(att_gru2_model.state_dict(), 'council_twenty_seven/sniper_att_gru2.pth')
    torch.save(att_gru3_model.state_dict(), 'council_twenty_seven/sniper_att_gru3.pth')
    
    # Gradient Boosting (3)
    xgb_model.save_model('council_twenty_seven/sniper_xgb.json')
    joblib.dump(lgb_model,  'council_twenty_seven/sniper_lgb.pkl')
    joblib.dump(cb_model,   'council_twenty_seven/sniper_cb.pkl')
    
    # Anomaly Shield + Scaler
    joblib.dump(shield_model, 'council_twenty_seven/sniper_shield.pkl')
    joblib.dump(x_scaler,     'council_twenty_seven/sniper_scaler.pkl')
    
    print("   ✅ ALL 26 Models + Anomaly Shield saved in: /council_twenty_seven/ directory!")
    print("   -> DL     (23): GRU x3, LSTM x2, MLP x2, BiLSTM x2, CNN1D x2, Transformer x3, TCN x2, ResNet1D x2, AttnLSTM x2, AttnGRU x3")
    print("   -> Boost   (3): XGB, LGB, CatBoost")

if __name__ == "__main__":
    run_pipeline()
