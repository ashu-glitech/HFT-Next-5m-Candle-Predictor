"""
╔══════════════════════════════════════════════════════════════════════╗
║  EURUSD Neural Forex Brain — Trainer                                ║
║  Trains V1 (Direction) + V2 (Pips Magnitude) models                ║
║  Input:  Last N 3-min candle CLOSE prices (EURUSD)                 ║
║  Output: V1 → UP/DOWN probability, V2 → pip move magnitude         ║
╚══════════════════════════════════════════════════════════════════════╝

HOW TO USE:
  1. Download EURUSD 3min CSV from Kaggle or use built-in cTrader fetcher
  2. Run:  python3 train_forex_neural.py --csv your_data.csv
       OR: python3 train_forex_neural.py --download   (fetches from cTrader)

CSV FORMAT expected (any of these column names work):
  time/date, open, high, low, close, volume (volume optional)

Output files:
  neural_forex_brain.pth       ← V1 Direction model
  neural_forex_v2_pips.pth     ← V2 Pip magnitude model
"""

import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
import os, sys, math

# ─── Config ──────────────────────────────────────────────────────────────────
WINDOW      = 20        # number of 3min candles looked back
EPOCHS_V1   = 60        # direction model epochs
EPOCHS_V2   = 60        # pips model epochs
BATCH       = 64
LR          = 1e-3
PIP         = 0.00001   # EURUSD 5-decimal
THRESHOLD   = 2.0       # pips — moves smaller than this = NEUTRAL (excluded from V1 training)

# ─── Model Architecture (MUST match ctrader_unified_server.py exactly) ────────
class TradingTransformerV1(nn.Module):
    """Brain V1 — Classification (UP/DOWN direction)"""
    def __init__(self, d_model=64, nhead=4, num_layers=3):
        super().__init__()
        self.map = nn.Linear(1, d_model)
        encoder_layers = nn.TransformerEncoderLayer(d_model, nhead, 256, batch_first=True)
        self.tf = nn.TransformerEncoder(encoder_layers, num_layers)
        self.out = nn.Linear(d_model, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.map(x.unsqueeze(-1))
        output = self.tf(x)
        return self.sigmoid(self.out(output[:, -1, :])).squeeze(-1)


class PipsTransformerV2(nn.Module):
    """Brain V2 — Regression (predicted pip intensity)"""
    def __init__(self, d_model=128, nhead=8, layers=4):
        super().__init__()
        self.map = nn.Linear(1, d_model)
        layer = nn.TransformerEncoderLayer(d_model, nhead, d_model * 4, batch_first=True)
        self.tf = nn.TransformerEncoder(layer, layers)
        self.out = nn.Linear(d_model, 1)

    def forward(self, x):
        x = self.map(x.unsqueeze(-1))
        return self.out(self.tf(x)[:, -1, :]).squeeze(-1)


# ─── Dataset ─────────────────────────────────────────────────────────────────
class CandleDataset(Dataset):
    """
    For each sample:
      X = last WINDOW candle closes (normalized via z-score)
      y_dir  = 1 if next candle closes higher, 0 if lower
      y_pips = absolute pip move of next candle
    """
    def __init__(self, closes: np.ndarray):
        self.X_norm   = []
        self.X_ret    = []
        self.y_dir    = []
        self.y_pips   = []

        for i in range(WINDOW + 1, len(closes) - 1):
            window      = closes[i - WINDOW: i]          # shape: (WINDOW,)
            prev_window = closes[i - WINDOW - 1: i - 1]  # shape: (WINDOW,) — shifted by 1
            nxt         = closes[i]

            # Normalized prices (for V1)
            mu, std = window.mean(), window.std() + 1e-8
            norm = (window - mu) / std

            # Candle-to-candle returns in pips (for V2)
            rets = (window - prev_window) / (prev_window + 1e-10) * 10000

            pip_move  = (nxt - closes[i - 1]) / PIP
            direction = 1 if nxt > closes[i - 1] else 0

            self.X_norm.append(norm.astype(np.float32))
            self.X_ret.append(rets.astype(np.float32))
            self.y_dir.append(direction)
            self.y_pips.append(abs(pip_move))

        self.X_norm  = torch.tensor(np.array(self.X_norm))
        self.X_ret   = torch.tensor(np.array(self.X_ret))
        self.y_dir   = torch.tensor(self.y_dir, dtype=torch.float32)
        self.y_pips  = torch.tensor(self.y_pips, dtype=torch.float32)


    def __len__(self):
        return len(self.y_dir)

    def __getitem__(self, idx):
        return self.X_norm[idx], self.X_ret[idx], self.y_dir[idx], self.y_pips[idx]

# ─── Load CSV ─────────────────────────────────────────────────────────────────
def load_csv(path: str) -> np.ndarray:
    print(f"📂 Loading {path} …")
    df = pd.read_csv(path)

    # Normalize column names
    df.columns = df.columns.str.lower().str.strip()

    # Find close column
    close_col = None
    for c in ['close', 'price', 'last', 'bid']:
        if c in df.columns:
            close_col = c
            break
    if close_col is None:
        raise ValueError(f"No 'close' column found. Available: {list(df.columns)}")

    closes = df[close_col].dropna().values.astype(np.float64)
    print(f"  ✅ {len(closes):,} rows loaded. Price range: {closes.min():.5f} – {closes.max():.5f}")
    return closes

# ─── Train V1 (Direction) ─────────────────────────────────────────────────────
def train_v1(dataset: CandleDataset, device):
    print("\n" + "═"*60)
    print("🧠 Training V1 — Direction (UP/DOWN binary classifier)")
    print("═"*60)

    # Balance classes (UP vs DOWN)
    n = len(dataset)
    idx_up   = [i for i in range(n) if dataset.y_dir[i] == 1]
    idx_down = [i for i in range(n) if dataset.y_dir[i] == 0]
    min_cls  = min(len(idx_up), len(idx_down))
    balanced = torch.utils.data.Subset(dataset, idx_up[:min_cls] + idx_down[:min_cls])

    split = int(0.85 * len(balanced))
    train_ds, val_ds = torch.utils.data.random_split(balanced, [split, len(balanced) - split])

    train_dl = DataLoader(train_ds, batch_size=BATCH, shuffle=True)
    val_dl   = DataLoader(val_ds,   batch_size=BATCH)

    model = TradingTransformerV1().to(device)
    opt   = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS_V1)
    loss_fn = nn.BCELoss()

    best_acc = 0.0
    best_state = None

    for ep in range(1, EPOCHS_V1 + 1):
        model.train()
        total_loss = 0
        for xn, xr, yd, yp in train_dl:
            xn, yd = xn.to(device), yd.to(device)
            pred = model(xn)
            loss = loss_fn(pred, yd)
            opt.zero_grad(); loss.backward(); opt.step()
            total_loss += loss.item()
        sched.step()

        # Validation accuracy
        model.eval()
        correct = 0
        with torch.no_grad():
            for xn, xr, yd, yp in val_dl:
                xn, yd = xn.to(device), yd.to(device)
                pred = model(xn)
                correct += ((pred > 0.5).float() == yd).sum().item()
        acc = correct / len(val_ds) * 100

        if acc > best_acc:
            best_acc = acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if ep % 10 == 0 or ep == 1:
            print(f"  Epoch {ep:3d}/{EPOCHS_V1} | loss={total_loss/len(train_dl):.4f} | val_acc={acc:.1f}% | best={best_acc:.1f}%")

    model.load_state_dict(best_state)
    print(f"\n  🏆 Best V1 accuracy: {best_acc:.1f}%")
    return model

# ─── Train V2 (Pip Magnitude) ─────────────────────────────────────────────────
def train_v2(dataset: CandleDataset, device):
    print("\n" + "═"*60)
    print("🧠 Training V2 — Pip Magnitude (regression)")
    print("═"*60)

    n = len(dataset)
    split  = int(0.85 * n)
    train_ds, val_ds = torch.utils.data.random_split(dataset, [split, n - split])

    train_dl = DataLoader(train_ds, batch_size=BATCH, shuffle=True)
    val_dl   = DataLoader(val_ds,   batch_size=BATCH)

    model   = PipsTransformerV2().to(device)
    opt     = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
    sched   = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS_V2)
    loss_fn = nn.HuberLoss(delta=5.0)    # robust to outlier pip spikes

    best_loss = float('inf')
    best_state = None

    pip_mean = dataset.y_pips.mean().item()
    pip_std  = dataset.y_pips.std().item()
    print(f"  Pip stats: mean={pip_mean:.2f} std={pip_std:.2f} max={dataset.y_pips.max():.2f}")

    for ep in range(1, EPOCHS_V2 + 1):
        model.train()
        total_loss = 0
        for xn, xr, yd, yp in train_dl:
            xr, yp = xr.to(device), yp.to(device)
            pred = model(xr)
            loss = loss_fn(pred, yp)
            opt.zero_grad(); loss.backward(); opt.step()
            total_loss += loss.item()
        sched.step()

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for xn, xr, yd, yp in val_dl:
                xr, yp = xr.to(device), yp.to(device)
                pred = model(xr)
                val_loss += loss_fn(pred, yp).item()
        val_loss /= len(val_dl)

        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if ep % 10 == 0 or ep == 1:
            print(f"  Epoch {ep:3d}/{EPOCHS_V2} | loss={total_loss/len(train_dl):.4f} | val_loss={val_loss:.4f} | best={best_loss:.4f}")

    model.load_state_dict(best_state)
    print(f"\n  🏆 Best V2 val loss: {best_loss:.4f}")
    return model

# ─── Download from cTrader ────────────────────────────────────────────────────
def download_from_ctrader():
    """
    Use cTrader Open API to download 30 days of EURUSD 3min bars.
    Saves to eurusd_3min_live.csv
    """
    print("📡 Downloading EURUSD 3min data from cTrader…")
    try:
        from ctrader_open_api import Client, Protobuf, TcpProtocol, EndPoints
        from ctrader_open_api.messages.OpenApiMessages_pb2 import (
            ProtoOAApplicationAuthReq, ProtoOAApplicationAuthRes,
            ProtoOAVersionReq, ProtoOAVersionRes,
            ProtoOAGetAccountListByAccessTokenReq, ProtoOAGetAccountListByAccessTokenRes,
            ProtoOAAccountAuthReq, ProtoOAAccountAuthRes,
            ProtoOAGetTrendbarsReq, ProtoOAGetTrendbarsRes,
        )
        from ctrader_open_api.messages.OpenApiModelMessages_pb2 import ProtoOATrendbarPeriod
        from twisted.internet import reactor as twisted_reactor
    except ImportError as e:
        print(f"❌ Import error: {e}. Use --csv instead.")
        sys.exit(1)

    # Credentials from your server config
    CLIENT_ID     = "23872_nL8DgsN2OiQQL2QwmlRI8hu0jP7K14LPsjKAYPux02Pj1Yk22m"
    CLIENT_SECRET = "tzUpwCOS5F7toUO2LeSD1LbxWo95e5tplrZixCUumzGergUixW"
    ACCESS_TOKEN  = "u_0YxW-N8qIWTQR_IFiI3LnmFvkQET_54pLIDnoyHZo"
    EURUSD_ID     = 1

    all_bars = []
    client   = Client(EndPoints.PROTOBUF_DEMO_HOST, EndPoints.PROTOBUF_PORT, TcpProtocol)

    def on_connected(c):
        req = ProtoOAVersionReq(); c.send(req)

    def on_msg(c, message):
        msg = Protobuf.extract(message)
        if isinstance(msg, ProtoOAVersionRes):
            req = ProtoOAApplicationAuthReq()
            req.clientId = CLIENT_ID; req.clientSecret = CLIENT_SECRET
            c.send(req)
        elif isinstance(msg, ProtoOAApplicationAuthRes):
            req = ProtoOAGetAccountListByAccessTokenReq()
            req.accessToken = ACCESS_TOKEN; c.send(req)
        elif isinstance(msg, ProtoOAGetAccountListByAccessTokenRes):
            acct_id = msg.ctidTraderAccount[0].ctidTraderAccountId
            req = ProtoOAAccountAuthReq()
            req.ctidTraderAccountId = acct_id
            req.accessToken = ACCESS_TOKEN; c.send(req)
        elif isinstance(msg, ProtoOAAccountAuthRes):
            acct_id = msg.ctidTraderAccountId
            now_ms  = int(__import__('time').time() * 1000)
            req = ProtoOAGetTrendbarsReq()
            req.ctidTraderAccountId = acct_id
            req.symbolId = EURUSD_ID
            req.period   = ProtoOATrendbarPeriod.M3
            req.fromTimestamp = now_ms - int(30 * 24 * 60 * 60 * 1000)  # 30 days
            req.toTimestamp   = now_ms
            c.send(req)
        elif isinstance(msg, ProtoOAGetTrendbarsRes):
            for b in msg.trendbar:
                low  = b.low / 100000.0
                op   = low + b.deltaOpen  / 100000.0
                hi   = low + b.deltaHigh  / 100000.0
                cl   = low + b.deltaClose / 100000.0
                ts   = b.utcTimestampInMinutes * 60 * 1000
                all_bars.append({'time': ts, 'open': op, 'high': hi, 'low': low, 'close': cl})
            print(f"  ✅ {len(all_bars)} bars downloaded")
            twisted_reactor.stop()

    client.setConnectedCallback(on_connected)
    client.setMessageReceivedCallback(on_msg)
    client.startService()
    twisted_reactor.run()

    if not all_bars:
        print("❌ No data received"); sys.exit(1)

    df = pd.DataFrame(all_bars).sort_values('time')
    path = 'eurusd_3min_live.csv'
    df.to_csv(path, index=False)
    print(f"  💾 Saved to {path} ({len(df)} rows)")
    return path

# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Train EURUSD Neural Forex Models")
    parser.add_argument('--csv',      type=str, help='Path to OHLC CSV file')
    parser.add_argument('--download', action='store_true', help='Download from cTrader first')
    parser.add_argument('--window',   type=int, default=20, help='Lookback window (default=20)')
    parser.add_argument('--epochs',   type=int, default=60, help='Training epochs (default=60)')
    args = parser.parse_args()

    global WINDOW, EPOCHS_V1, EPOCHS_V2
    WINDOW    = args.window
    EPOCHS_V1 = EPOCHS_V2 = args.epochs

    device = torch.device('mps' if torch.backends.mps.is_available() else
                          'cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️  Device: {device}")

    # Get data
    if args.download:
        csv_path = download_from_ctrader()
    elif args.csv:
        csv_path = args.csv
    else:
        # Try default paths
        for p in ['eurusd_3min_live.csv', 'eurusd_3min.csv', 'EURUSD_3min.csv', 'data.csv']:
            if os.path.exists(p):
                csv_path = p
                print(f"📂 Auto-detected: {p}")
                break
        else:
            print("❌ No CSV found. Run with --csv path/to/data.csv  or  --download")
            print("\n  Kaggle datasets to use:")
            print("  → 'EURUSD Historical Data' (search on kaggle.com)")
            print("  → OR: python3 train_forex_neural.py --download  (fetches from cTrader)")
            sys.exit(1)

    closes = load_csv(csv_path)

    if len(closes) < WINDOW + 100:
        print(f"❌ Not enough data: {len(closes)} rows, need at least {WINDOW + 100}")
        sys.exit(1)

    print(f"\n📊 Building dataset with window={WINDOW}, {len(closes):,} candles…")
    dataset = CandleDataset(closes)
    print(f"  Samples: {len(dataset):,}  |  UP: {int(dataset.y_dir.sum()):,}  DOWN: {int((1-dataset.y_dir).sum()):,}")
    print(f"  Avg pip move: {dataset.y_pips.mean():.2f}  Max: {dataset.y_pips.max():.2f}")

    # Train V1 — Direction
    v1_model = train_v1(dataset, device)
    torch.save(v1_model.state_dict(), 'neural_forex_brain.pth')
    print(f"\n  💾 V1 saved → neural_forex_brain.pth")

    # Train V2 — Pips
    v2_model = train_v2(dataset, device)
    torch.save(v2_model.state_dict(), 'neural_forex_v2_pips.pth')
    print(f"\n  💾 V2 saved → neural_forex_v2_pips.pth")

    print("\n" + "═"*60)
    print("✅ Training complete!")
    print("  Restart ctrader_unified_server.py to use the new models.")
    print("═"*60)

if __name__ == '__main__':
    main()
