import pandas as pd
import numpy as np
import glob
import os
import gc
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split

# ═══════════════════════════════════════════════════════════════════════════════
# 🔱 V9.0 LSTM SEQUENCE SNIPER — INSTITUTIONAL TICK READER 🛡️🧿
# ═══════════════════════════════════════════════════════════════════════════════
# NOT feature engineering. NOT guessing.
# LSTM reads raw 300-tick sequence tick-by-tick and LEARNS the pattern itself.
# Train: Parts 1-4 | Blind Test: Part 5
# Target: Next 3m (~180 ticks) candle direction
# ═══════════════════════════════════════════════════════════════════════════════

DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEQ_LEN    = 300     # Last 300 ticks fed to LSTM
STEP       = 30      # Sample every 30 ticks (speed + diversity)
HORIZON    = 180     # Next 3m in ticks (~3 minutes)
EPOCHS     = 200
BATCH_SIZE = 256
FEATURES   = 5       # Per-tick features (see below)

# ─────────────────────────────────────────────────────────────────────────────
# MODEL: Bidirectional LSTM + Self-Attention + Classifier
# ─────────────────────────────────────────────────────────────────────────────
class LSTMSniper(nn.Module):
    def __init__(self):
        super().__init__()
        # Bidirectional LSTM reads the tick sequence both forward and backward
        self.lstm = nn.LSTM(
            input_size=FEATURES,
            hidden_size=128,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.2
        )
        # Self-Attention: which ticks matter most?
        self.attn = nn.Linear(256, 1)

        # Classifier head
        self.head = nn.Sequential(
            nn.Linear(256, 128), nn.SiLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64), nn.SiLU(),
            nn.Linear(64, 2)   # UP or DOWN
        )

    def forward(self, x):
        # x: (batch, seq_len, features)
        out, _ = self.lstm(x)           # out: (batch, seq_len, 256)
        # Attention weights
        w = torch.softmax(self.attn(out), dim=1)  # (batch, seq_len, 1)
        ctx = (w * out).sum(dim=1)      # (batch, 256) — weighted average
        return self.head(ctx)

# ─────────────────────────────────────────────────────────────────────────────
# FEATURE ENGINEERING: 5 per-tick features from raw OHLCV ticks
# ─────────────────────────────────────────────────────────────────────────────
def build_sequences(path, max_rows=None):
    """
    For each position i (step=STEP), extract:
      - Last SEQ_LEN ticks as sequence
      - Label: 1 if next HORIZON ticks price goes UP, else 0
    
    Per-tick features (normalized):
      0: ask_return (pip change from prev tick)
      1: bid_return (pip change from prev tick)
      2: ask_vol (normalized by window mean)
      3: bid_vol (normalized by window mean)
      4: spread  (ask - bid in pips)
    """
    print(f"📡 Building Sequences: {os.path.basename(path)}")
    try:
        df = pd.read_csv(path, usecols=['ask', 'bid', 'ask_vol', 'bid_vol'], nrows=max_rows)
        arr = df.values.astype(np.float64); del df; gc.collect()
    except Exception as e:
        print(f"   ❌ Load Error: {e}"); return [], []

    # Raw returns in pips
    ask = arr[:, 0]; bid = arr[:, 1]
    ask_v = arr[:, 2]; bid_v = arr[:, 3]

    ask_ret = np.diff(ask, prepend=ask[0]) * 100000.0
    bid_ret = np.diff(bid, prepend=bid[0]) * 100000.0
    spread  = (ask - bid) * 100000.0

    # Rolling normalization for volume (window=300)
    def rolling_norm(v, w=300):
        out = np.zeros_like(v)
        for i in range(len(v)):
            start = max(0, i - w)
            mu = np.mean(v[start:i+1]) + 1e-9
            out[i] = v[i] / mu
        return np.clip(out, 0, 10)

    ask_v_n = rolling_norm(ask_v)
    bid_v_n = rolling_norm(bid_v)

    # Stack 5 features: (N, 5)
    raw = np.stack([ask_ret, bid_ret, ask_v_n, bid_v_n, spread], axis=1)

    # Clamp extreme values
    raw = np.clip(raw, -10, 10)

    X, Y = [], []
    total = len(arr)
    n_samples = 0

    for i in range(SEQ_LEN, total - HORIZON - 1, STEP):
        seq = raw[i-SEQ_LEN:i]          # shape (300, 5) — ONLY HISTORY

        # Label: did mid-price go up over next HORIZON ticks?
        mid_now  = (arr[i, 0] + arr[i, 1]) / 2.0
        mid_next = (arr[i + HORIZON, 0] + arr[i + HORIZON, 1]) / 2.0
        label = 1 if mid_next > mid_now else 0

        X.append(seq.astype(np.float32))
        Y.append(label)
        n_samples += 1

    print(f"   ✅ Sequences: {n_samples} | UP: {sum(Y)} | DOWN: {n_samples-sum(Y)}")
    return X, Y

# ─────────────────────────────────────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────────────────
def run_v90_lstm_sniper():
    print(f"\n{'═'*80}")
    print(f"🔱 V9.0 LSTM SEQUENCE SNIPER — {DEVICE}")
    print(f"{'═'*80}\n")

    files = sorted(glob.glob("/kaggle/input/**/EURUSD_V3_PART_*.csv", recursive=True))
    if not files: files = sorted(glob.glob("EURUSD_V3_PART_*.csv"))
    if not files: print("❌ NO CSV FOUND!"); return

    train_files = files[:4]
    test_file   = files[4] if len(files) > 4 else files[-1]

    # ── PHASE 1: BUILD TRAINING SEQUENCES FROM PARTS 1-4 ─────────────────
    print("━━━ PHASE 1: SEQUENCE MINING (Parts 1-4) ━━━")
    X_all, Y_all = [], []
    for f in train_files:
        x, y = build_sequences(f, max_rows=500000)
        X_all.extend(x); Y_all.extend(y)

    print(f"\n✅ TOTAL TRAINING SEQUENCES: {len(X_all)}")
    print(f"   ⬆ UP: {sum(Y_all)} | ⬇ DOWN: {len(Y_all)-sum(Y_all)}")

    if len(X_all) < 100:
        print("❌ Too few sequences!"); return

    X_tensor = torch.tensor(np.array(X_all), dtype=torch.float32)
    Y_tensor = torch.tensor(Y_all, dtype=torch.long)
    del X_all, Y_all; gc.collect()

    # Train/Val split (90/10)
    dataset = TensorDataset(X_tensor, Y_tensor)
    val_size = int(0.1 * len(dataset))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  pin_memory=(DEVICE.type=="cuda"))
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, pin_memory=(DEVICE.type=="cuda"))

    # ── PHASE 2: LSTM TRAINING ────────────────────────────────────────────
    print(f"\n━━━ PHASE 2: LSTM TRAINING ({EPOCHS} EPOCHS) ━━━")
    model = LSTMSniper().to(DEVICE)
    opt   = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    sched = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    crit  = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    best_state   = None

    for ep in range(1, EPOCHS + 1):
        # Train
        model.train()
        train_correct, train_total = 0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            out = model(xb)
            loss = crit(out, yb)
            loss.backward(); opt.step()
            train_correct += (out.argmax(1) == yb).sum().item()
            train_total   += len(yb)
        sched.step()

        # Validate
        if ep % 20 == 0 or ep == 1:
            model.eval()
            val_correct, val_total = 0, 0
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                    out = model(xb)
                    val_correct += (out.argmax(1) == yb).sum().item()
                    val_total   += len(yb)
            tr_acc  = train_correct / train_total * 100
            val_acc = val_correct   / val_total   * 100
            print(f"   🔱 Epoch {ep:3d}/{EPOCHS} | Train: {tr_acc:.1f}% | Val: {val_acc:.1f}%")
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    print(f"\n   🏆 Best Validation Accuracy: {best_val_acc:.2f}%")

    # ── PHASE 3: BLIND TEST ON PART 5 ─────────────────────────────────────
    print(f"\n━━━ PHASE 3: BLIND TEST — {os.path.basename(test_file)} ━━━")
    X_test, Y_test = build_sequences(test_file)

    if len(X_test) < 10:
        print("❌ Too few test sequences!"); return

    X_val   = torch.tensor(np.array(X_test), dtype=torch.float32)
    val_set = TensorDataset(X_val, torch.tensor(Y_test, dtype=torch.long))
    val_ldr = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False)

    model.eval()
    all_preds, all_conf, all_labels = [], [], []
    with torch.no_grad():
        for xb, yb in val_ldr:
            xb = xb.to(DEVICE)
            out  = model(xb).cpu()
            conf = torch.softmax(out, dim=1)
            all_preds.extend(out.argmax(1).numpy())
            all_conf.extend(conf.max(1).values.numpy())
            all_labels.extend(yb.numpy())

    # ── PHASE 4: REPORT ────────────────────────────────────────────────────
    correct = sum(p == l for p, l in zip(all_preds, all_labels))
    total   = len(all_labels)
    acc     = correct / total * 100
    avg_conf = np.mean(all_conf) * 100

    # High-conviction signals only (confidence > 65%)
    hc_preds  = [(p, l) for p, l, c in zip(all_preds, all_labels, all_conf) if c > 0.65]
    hc_acc    = sum(p == l for p, l in hc_preds) / max(1, len(hc_preds)) * 100

    print(f"\n{'═'*80}")
    print(f"🔱 LSTM SNIPER FINAL REPORT (V9.0)")
    print(f"{'═'*80}")
    print(f"\n{'PREDICTED':<12} | {'CONFIDENCE':<12} | {'REAL 3M':<10} | {'STATUS'}")
    print(f"{'-'*50}")

    wins = 0
    for i in range(len(all_preds) - 30, len(all_preds)):
        direction = "UP 📈  " if all_preds[i] == 1 else "DOWN 📉"
        real      = "UP"      if all_labels[i] == 1 else "DOWN"
        status    = "✅ WIN"  if all_preds[i] == all_labels[i] else "❌ LOSS"
        print(f"{direction:<12} | {all_conf[i]*100:>9.1f}% | {real:<10} | {status}")
        if all_preds[i] == all_labels[i]: wins += 1

    print(f"\n{'═'*80}")
    print(f"📊 TOTAL SIGNALS      : {total}")
    print(f"📊 BLIND TEST ACCURACY: {acc:.2f}%")
    print(f"📊 AVG CONFIDENCE     : {avg_conf:.1f}%")
    print(f"📊 HIGH-CONV (>65%)   : {len(hc_preds)} signals → {hc_acc:.2f}% accuracy")
    print(f"📊 BEST VAL ACCURACY  : {best_val_acc:.2f}%")
    verdict = "🔱 GOD-MODE" if acc >= 80 else "🎯 ELITE" if acc >= 65 else "⚡ LEARNING"
    print(f"\n🏛️  VERDICT: {verdict}")
    print(f"{'═'*80}")

if __name__ == "__main__":
    run_v90_lstm_sniper()
