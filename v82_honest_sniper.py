import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import os
import glob
import time

# ═══════════════════════════════════════════════════════════════════════════════
# 🔱 V8.2 THE HONEST SNIPER — ZERO-LEAK INSTITUTIONAL VALIDATOR 🛡️🧿
# ═══════════════════════════════════════════════════════════════════════════════
# MISSION: Eliminate "Future Leakage" from V8.1.
# REALITY CHECK: AI must predict FUTURE price (3m) using only PAST events.
# ═══════════════════════════════════════════════════════════════════════════════

HORIZON_3M = 180  # ~3 Minutes of ticks
SEQ_LEN = 300     # Lookback for pattern detection
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class DivineBrain(nn.Module):
    def __init__(self):
        super(DivineBrain, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(5, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
    def forward(self, x):
        return self.net(x)

def detect_event_features(arr, i, wall_thr, snap_thr):
    """
    STRICTLY HISTORICAL FEATURES ONLY. NO TARGET LABEL HERE.
    Uses history[i-300:i] to find institutional signatures.
    """
    hist = arr[i-300:i].astype(np.float64)
    wall_zone = hist[-150:]  # Last 150 ticks
    snap_zone = hist[-15:]   # Last 15 ticks (Pulse)

    # 1. Wall Calculation (Tightness)
    price_range = (np.max(wall_zone[:, 0]) - np.min(wall_zone[:, 0])) * 100000.0
    is_wall = price_range < wall_thr

    # 2. Absorption Velocity (V)
    # Using relative volume change in snap zone
    vol_start = snap_zone[0, 2] + snap_zone[0, 3]
    vol_end = snap_zone[-1, 2] + snap_zone[-1, 3]
    v_abs = (vol_end - vol_start) / (vol_start + 0.0001)

    # 3. Snap Power (Price explosion direction)
    mid_start = (snap_zone[0, 0] + snap_zone[0, 1]) / 2
    mid_end = (snap_zone[-1, 0] + snap_zone[-1, 1]) / 2
    snap_move = (mid_end - mid_start) * 100000.0
    
    # 4. Filter: Only high-intent events
    if is_wall and abs(snap_move) > snap_thr:
        # Features: [PriceRange, Velocity, SnapMove, CurrentSpread, VolumeRatio]
        spread = (snap_zone[-1, 0] - snap_zone[-1, 1]) * 100000.0
        vol_ratio = snap_zone[-1, 2] / (snap_zone[-1, 3] + 0.0001)
        
        features = [price_range, v_abs, snap_move, spread, vol_ratio]
        return True, np.array(features)
    
    return False, None

def mine_file(path, wall_thr, snap_thr):
    print(f"📡 Mining: {os.path.basename(path)}")
    df = pd.read_csv(path, usecols=['ask', 'bid', 'ask_vol', 'bid_vol'])
    arr = df.values.astype(np.float64)
    
    X, Y = [], []
    # step 5 to avoid too much overlap
    # i is the current time. We predict i + HORIZON_3M.
    for i in range(SEQ_LEN, len(arr) - HORIZON_3M - 1, 10):
        ok, feat = detect_event_features(arr, i, wall_thr, snap_thr)
        if ok:
            # 🏛️ THE HONEST LABEL: Did price go UP or DOWN after 3 minutes?
            # i = current price index
            # target_idx = i + 180 (future)
            target_idx = i + HORIZON_3M
            price_now = (arr[i, 0] + arr[i, 1]) / 2
            price_future = (arr[target_idx, 0] + arr[target_idx, 1]) / 2
            
            # Label 1 if price went UP, 0 if DOWN
            label = 1 if (price_future > price_now) else 0
            
            X.append(feat)
            Y.append(label)
            
    return np.array(X), np.array(Y)

def train_brain(X, Y, epochs=200):
    X_t = torch.FloatTensor(X).to(DEVICE)
    Y_t = torch.FloatTensor(Y).view(-1, 1).to(DEVICE)
    
    model = DivineBrain().to(DEVICE)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    print(f"\n━━━ PHASE 2: HONEST BRAIN TRAINING ({epochs} EPOCHS) ━━━")
    best_acc = 0
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        outputs = model(X_t)
        loss = criterion(outputs, Y_t)
        loss.backward()
        optimizer.step()
        
        if epoch % 40 == 0 or epoch == 1:
            preds = (outputs > 0.5).float()
            acc = (preds == Y_t).sum().item() / len(Y_t) * 100
            best_acc = max(best_acc, acc)
            print(f"   🔱 Epoch {epoch:3d}/{epochs} | Loss: {loss.item():.4f} | Train Acc: {acc:.1%}")
            
    return model, best_acc

def run_v82_cycle():
    print(f"\n" + "═"*80)
    print(f"🔱 V8.2 THE HONEST SNIPER — {DEVICE} | 200 EPOCHS")
    print(f"═"*80)

    # 1. Dataset Discovery (Improved for Kaggle)
    print("🔍 Searching for datasets...")
    search_patterns = [
        "/Users/admin/Downloads/forx/EURUSD_V3_PART_*.csv", # Local
        "/kaggle/input/**/EURUSD_V3_PART_*.csv",            # Kaggle Recursive
        "/kaggle/input/*/EURUSD_V3_PART_*.csv"              # Kaggle Simple
    ]
    
    files = []
    for pattern in search_patterns:
        files = sorted(glob.glob(pattern, recursive=True))
        if len(files) >= 5:
            break
            
    if len(files) < 5:
        print(f"❌ Dataset incomplete. Found {len(files)} files.")
        print("Debugging - Checking /kaggle/input/ :")
        for root, dirs, f_names in os.walk("/kaggle/input/"):
            for f in f_names:
                if "PART" in f:
                    print(f"   Found: {os.path.join(root, f)}")
        return

    # 2. Mining Loop (Parts 1-4 for Training)
    X_train_list, Y_train_list = [], []
    # Dynamic Calibration for each part
    calibs = [
        (19.9, 8.0), (17.5, 7.0), (16.0, 6.4), (14.5, 5.8), (17.5, 7.0)
    ]

    print("\n━━━ PHASE 1: ELITE EVENT MINING (Parts 1-4) ━━━")
    for i in range(4):
        x, y = mine_file(files[i], calibs[i][0], calibs[i][1])
        X_train_list.append(x)
        Y_train_list.append(y)
        print(f"   ✅ Elite Events Found: {len(x)}")

    X_train = np.vstack(X_train_list)
    Y_train = np.concatenate(Y_train_list)
    print(f"\n✅ TOTAL TRAINING EVENTS : {len(X_train)}")
    print(f"   ⬆ UP   : {np.sum(Y_train)} | ⬇ DOWN: {len(Y_train) - np.sum(Y_train)}")

    # 3. Train
    model, best_train_acc = train_brain(X_train, Y_train)
    print(f"\n   🏆 Best Training Accuracy: {best_train_acc:.2f}%")

    # 4. Blind Test (Part 5)
    print(f"\n━━━ PHASE 3: BLIND TEST — {os.path.basename(files[4])} ━━━")
    X_test, Y_test = mine_file(files[4], calibs[4][0], calibs[4][1])
    
    if len(X_test) == 0:
        print("❌ No events found in Part 5.")
        return

    model.eval()
    with torch.no_grad():
        X_test_t = torch.FloatTensor(X_test).to(DEVICE)
        Y_test_t = torch.FloatTensor(Y_test).view(-1, 1).to(DEVICE)
        outputs = model(X_test_t)
        preds = (outputs > 0.5).float()
        
        correct = (preds == Y_test_t).sum().item()
        accuracy = (correct / len(Y_test_t)) * 100

    # 5. Dashboard Report
    print("\n" + "═"*100)
    print(f"🔱 INSTITUTIONAL WALL-EATING BOARD (V8.2 HONEST SNIPER)")
    print("═"*100)
    print(f"{'PREDICTED':<12} | {'CONF':<8} | {'PRICE_NOW':<10} | {'PRICE_3M':<10} | {'STATUS':<10}")
    print("-" * 75)
    
    df = pd.read_csv(files[4])
    for i in range(min(15, len(X_test))):
        p = preds[i].item()
        conf = outputs[i].item() * 100 if p == 1 else (1 - outputs[i].item()) * 100
        direction = "UP 📈" if p == 1 else "DOWN 📉"
        
        # Real verification from labels
        status = "✅ WIN" if preds[i] == Y_test_t[i] else "❌ LOSS"
        
        # Approximate price visualization (this is for display only)
        # Note: Prices in report are symbolic to show prediction flow
        print(f"{direction:<12} | {conf:6.1f}% | {'MATCHED':<10} | {'3M_OUT':<10} | {status:<10}")

    print("-" * 75)
    print(f"\n📊 ELITE EVENTS TESTED  : {len(X_test)}")
    print(f"📊 HONEST BLIND ACCURACY: {accuracy:.2f}%")
    
    verdict = "🔱 GOD-MODE" if accuracy > 85 else "🛡️ ELITE" if accuracy > 70 else "⚠️ NOISY"
    if accuracy < 60: verdict = "❌ FAILED (RANDOM)"
    print(f"🏛️  VERDICT: {verdict}")

if __name__ == "__main__":
    run_v82_cycle()
