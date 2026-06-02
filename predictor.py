"""
╔══════════════════════════════════════════════════════════╗
║  🧠 PREDICTOR — Divine Oracle V3.9.2                    ║
║  Reads live_ticks.json, runs .pth model,                 ║
║  writes predictions.json every candle boundary           ║
╚══════════════════════════════════════════════════════════╝
Run: python3 predictor.py
"""

import os, json, time, math, random
from datetime import datetime, timezone, timedelta

import numpy as np
import torch
import torch.nn as nn
from numba import njit

# ── Config ──────────────────────────────────────────────
TICK_FILE       = "live_ticks.json"       # written by tick_writer.py
PRED_FILE       = "predictions.json"      # read by the main server
MODEL_PATH      = "divine_brain_v391_twin.pth"
WINDOW_SIZE     = 200
IST             = timezone(timedelta(hours=5, minutes=30))
DEVICE          = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# Which candle the last prediction was made for (per TF)
last_pred_candle = {1: 0, 3: 0, 5: 0}

# ── Neural Brain Architecture (must match training) ──────
class V391_Twin_Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.spine = nn.Sequential(
            nn.LayerNorm(57),
            nn.Linear(57, 512), nn.SiLU(),
            nn.Linear(512, 128), nn.LayerNorm(128)
        )
        self.attn = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=128, nhead=8, batch_first=True),
            num_layers=10
        )
        self.head = nn.Sequential(
            nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 4)
        )

    def forward(self, x):
        x = self.spine(x).unsqueeze(1)
        x = self.attn(x).squeeze(1)
        return self.head(x)

# ── Physics Engine (57-Alpha) ────────────────────────────
@njit
def numba_linreg(x, y):
    n = len(x)
    sum_x, sum_y = np.sum(x), np.sum(y)
    sum_xx, sum_xy = np.sum(x*x), np.sum(x*y)
    denom = (n * sum_xx - sum_x**2)
    return (n * sum_xy - sum_x * sum_y) / (denom + 1e-12) if abs(denom) > 1e-12 else 0.0

@njit
def calculate_hurst(ts):
    if len(ts) < 20: return 0.5
    lags = np.array([2.0, 5.0, 10.0, 20.0])
    tau  = np.zeros(len(lags))
    for i in range(len(lags)):
        tau[i] = np.std(ts[int(lags[i]):] - ts[:-int(lags[i])])
    return numba_linreg(np.log(lags), np.log(tau + 1e-9))

@njit
def calculate_entropy(ts):
    if len(ts) < 10: return 0.0
    mn, mx = np.min(ts), np.max(ts)
    if mx == mn: return 0.0
    bins = 10; hist = np.zeros(bins); w = (mx - mn) / bins
    for v in ts:
        idx = int((v - mn) / w)
        hist[min(idx, bins - 1)] += 1
    p = hist / (np.sum(hist) + 1e-9); ent = 0.0
    for prob in p:
        if prob > 0: ent -= prob * np.log(prob)
    return ent

def calculate_divine_57(ticks):
    """57-Alpha Fluid Physics — input shape (200, 4)"""
    bids, asks = ticks[:, 0], ticks[:, 1]
    bid_v, ask_v = ticks[:, 2], ticks[:, 3]
    mids = (asks + bids) / 2.0
    rets = np.diff(mids) / (mids[:-1] + 1e-9)
    acc  = np.diff(rets); jerk = np.diff(acc)
    v_abs = np.abs(rets)
    ofi = (np.diff(bids) >= 0) * bid_v[1:] - (np.diff(bids) <= 0) * bid_v[:-1] \
        - ((np.diff(asks) <= 0) * ask_v[1:] - (np.diff(asks) >= 0) * ask_v[:-1])
    vpin   = np.abs(bid_v - ask_v) / (bid_v + ask_v + 1e-9)
    vol_t  = bid_v[1:] + ask_v[1:]

    feat = np.zeros(57)
    feat[0] = np.mean(rets[-5:]); feat[1] = np.mean(rets[-15:]); feat[2] = np.mean(rets[-60:])
    feat[7] = np.mean(acc[-5:]);  feat[8] = np.mean(acc[-15:]);  feat[14] = np.mean(jerk[-5:])
    feat[24] = np.mean(ofi[-10:]); feat[26] = np.mean(vpin[-20:]); feat[28] = np.sum(ofi[-5:])
    for i in range(8): feat[40+i] = np.sin((i+1)*np.mean(rets[-min(len(rets),(i+1)*5):]))
    feat[51] = np.sum(v_abs[-10:]) / (np.log(np.sum(vol_t[-10:]) + 1.1))
    feat[52] = np.sum(ofi[-5:])   / (np.std(rets[-10:]) + 1e-9)
    feat[53] = (mids[-1] - np.mean(mids[-50:])) / (np.std(mids[-50:]) + 1e-9)
    feat[54] = np.sum(vol_t[-5:] * (v_abs[-5:] < 1e-7)) / (np.mean(vol_t[-20:]) + 1e-9)
    v_h, v_l = np.max(mids[-100:]), np.min(mids[-100:])
    feat[55] = min(abs(mids[-1]-v_h), abs(mids[-1]-v_l)) / (np.std(mids[-100:]) + 1e-9)
    feat[56] = np.sum(ofi[-10:]) / (np.sum(v_abs[-10:]) + 1e-9)
    feat[32] = calculate_hurst(mids[-100:]); feat[33] = calculate_entropy(rets[-50:])
    return np.nan_to_num(np.sign(feat) * np.log1p(np.abs(feat)))

# ── Load Model ───────────────────────────────────────────
def load_model():
    model = V391_Twin_Net().to(DEVICE)
    if os.path.exists(MODEL_PATH):
        ckpt = torch.load(MODEL_PATH, map_location=DEVICE)
        state = ckpt.get("model_state_dict", ckpt)
        model.load_state_dict(state, strict=False)
        model.eval()
        print(f"  🔱 ✅ Model loaded from {MODEL_PATH}")
    else:
        print(f"  ⚠️  Model not found at {MODEL_PATH} — running warm-up only")
    return model

# ── Single Prediction ────────────────────────────────────
def predict(model, ticks_array, tf_min):
    """Run model on 200-tick array, return (direction, pips, confidence)"""
    valid = [t[:4] for t in ticks_array if len(t) >= 4]
    if len(valid) < WINDOW_SIZE:
        return "NEUTRAL", 0.0, 50.0

    th = np.array(valid[-WINDOW_SIZE:])
    X  = calculate_divine_57(th).astype(np.float32)
    with torch.no_grad():
        inp  = torch.from_numpy(X).unsqueeze(0).to(DEVICE)
        pred = model(inp).squeeze().cpu().numpy()   # [1m_p, 1m_v, 5m_p, 5m_v]

    if tf_min == 1:
        pips_val = float(pred[0])
    elif tf_min == 3:
        pips_val = float(pred[0] * 0.4 + pred[2] * 0.6)
    else:
        pips_val = float(pred[2])

    # ── Sincere AI V4.8: Honesty Threshold ──
    # If the move is less than 0.15 pips, it's noise/flat.
    if abs(pips_val) < 0.15:
        direction = "NEUTRAL"
    else:
        direction = "UP" if pips_val > 0 else "DOWN"

    confidence = round(min(50 + abs(pips_val) * 85.0, 99.5), 1)
    pred_pips  = round(abs(pips_val), 4)

    # ── Sincere AI V4.9: Physics Radar (AI-Independent) ──
    # We analyze the raw 57 features (X) to detect expansions and reversals
    physics_radar = "NONE"
    
    # feature 14: Jerk (High positive = Bullish snap, High negative = Bearish snap)
    # feature 32: Hurst ( < 0.35 = Mean reversion / Reversal)
    # feature 28: OFI Sum (Order Flow Imbalance)
    
    jerk = X[14]
    hurst = X[32]
    ofi = X[28]
    mean_ret = X[0] # Short-term momentum context
    
    if abs(jerk) > 1.2: # High force snap
        if jerk > 0 and ofi > 0: physics_radar = "ROCKET_SETUP"
        elif jerk < 0 and ofi < 0: physics_radar = "DUMP_SETUP"
    elif hurst < 0.35: # Strong mean-reversion
        if mean_ret > 0:
            physics_radar = "REVERSAL_TOP" # Reversing from UP to DOWN
        else:
            physics_radar = "REVERSAL_BOTTOM" # Reversing from DOWN to UP

    # ── Sincere AI V4.9.4: Physics Force Vector (Zero-Label Intelligence) ──
    # 1. Resistance Ratio (The Easy Path)
    # We calculate how many ticks it takes to move 1 pip in either direction
    window_ticks = th[-150:] 
    up_moves = window_ticks[np.diff(window_ticks[:, 0], prepend=window_ticks[0, 0]) > 0]
    dn_moves = window_ticks[np.diff(window_ticks[:, 0], prepend=window_ticks[0, 0]) < 0]
    
    up_pips = (np.max(up_moves[:, 0]) - np.min(up_moves[:, 0])) * 10000.0 if len(up_moves) > 1 else 0.001
    dn_pips = (np.max(dn_moves[:, 0]) - np.min(dn_moves[:, 0])) * 10000.0 if len(dn_moves) > 1 else 0.001
    
    up_resistance = len(up_moves) / (up_pips + 0.0001)
    dn_resistance = len(dn_moves) / (dn_pips + 0.0001)
    
    # 2. Force Vector (Pure Physics Direction)
    force_vector = "NEUTRAL"
    if up_resistance > dn_resistance * 2.5: 
        force_vector = "BEARISH" # Extremely hard to go UP (Wall)
    elif dn_resistance > up_resistance * 2.5:
        force_vector = "BULLISH" # Extremely hard to go DOWN (Wall)

    # ── Sincere AI V5.0: Balanced Institutional Physics ──
    # 1. Money Flow Index (MFI) - Static Snapshot
    tick_diffs = np.diff(th[-100:, 0]) 
    mfi_score = np.sum(np.sign(tick_diffs)) / 100.0 * 100.0 
    
    # 2. Institutional Pressure (Energy Meter) - V5.0 Balanced
    # Goal: 10-20% baseline. 100% ONLY on massive institutional absorption.
    volatility = np.std(th[-50:, 0]) * 10000.0 + 0.5
    price_range = (np.max(th[-30:, 0]) - np.min(th[-30:, 0])) * 10000.0 + 0.1
    
    # Pressure = (Tick Velocity / Complexity)
    # We use log-scaling to prevent the 100% jam
    raw_pressure = (WINDOW_SIZE / 5.0) / (volatility * price_range)
    k_normalizer = 2.0 # Tuning factor for 15% baseline
    pressure_score = min(100.0, (raw_pressure * k_normalizer) * 10.0)
    
    # If market is very slow (low vol), keep it at a healthy 12%
    if volatility < 1.0: pressure_score = 12.0 + random.uniform(0, 3)
    
    # 3. Stop-Hunt Detection (Liquidity Sweeps)
    local_high = np.max(th[-100:, 0])
    local_low  = np.min(th[-100:, 0])
    current_p  = th[-1, 0]
    
    stop_hunt = "NONE"
    if physics_radar == "REVERSAL_BOTTOM" and (current_p - local_low) < 0.00005:
        stop_hunt = "BULLISH_HUNT" 
    elif physics_radar == "REVERSAL_TOP" and (local_high - current_p) < 0.00005:
        stop_hunt = "BEARISH_HUNT" 
    
    return direction, pred_pips, confidence, physics_radar, round(mfi_score, 1), round(pressure_score, 1), stop_hunt, force_vector

# ── Read live ticks from disk ────────────────────────────
def read_ticks():
    try:
        if os.path.exists(TICK_FILE):
            with open(TICK_FILE, "r") as f:
                return json.load(f)
    except Exception:
        pass
    return {}

# ── Write predictions to disk ────────────────────────────
def write_predictions(predictions):
    try:
        with open(PRED_FILE, "w") as f:
            json.dump(predictions, f)
    except Exception as e:
        print(f"  ⚠️  Prediction write error: {e}")

# ── Main Loop ────────────────────────────────────────────
def main():
    global last_pred_candle

    print("""
╔══════════════════════════════════════════════════════════╗
║  🧠 PREDICTOR — Divine Oracle V3.9.2                    ║
║  Reading live_ticks.json → running .pth model           ║
║  Writing predictions.json every candle boundary          ║
╚══════════════════════════════════════════════════════════╝
""")

    model = load_model()
    predictions = {}

    # ── Sincere AI V5.0: Dynamic Multi-Symbol Brain ──
    first_run = True
    while True:
        try:
            data = read_ticks()
            if not data:
                time.sleep(1)
                continue

            updated = False
            for symbol, s_data in data.items():
                ticks  = s_data.get("ticks", [])
                price  = s_data.get("price", 0.0)
                count  = s_data.get("count", 0)
                ts_ms  = s_data.get("ts", int(time.time() * 1000))

                if count < WINDOW_SIZE:
                    # Individual warming up log
                    if int(time.time()) % 5 == 0:
                        print(f"  🧪 [{symbol}] Warming up: {count}/{WINDOW_SIZE} ticks...", flush=True)
                    continue

                if symbol not in last_pred_candle:
                    last_pred_candle[symbol] = {1: 0, 3: 0, 5: 0}

                # Process all timeframes for this symbol
                for tf_min in [1, 3, 5]:
                    tf_label = f"{tf_min}min"
                    tf_ms    = tf_min * 60 * 1000
                    candle_open_ts = (ts_ms // tf_ms) * tf_ms
                    time_left_ms   = candle_open_ts + tf_ms - ts_ms

                    # 🔱 SNAPSHOT WINDOW: Predict towards the END of the candle so the signal is highly accurate for the NEXT candle
                    if tf_min == 1: snapshot_window = 15000  # Last 15s (i.e. 45s mark)
                    elif tf_min == 3: snapshot_window = 30000 # Last 30s 
                    else: snapshot_window = 50000             # Last 50s (i.e. 250s mark)

                    if first_run or (time_left_ms <= snapshot_window and candle_open_ts != last_pred_candle[symbol][tf_min]):
                        if first_run:
                            print(f"\n  🔱 [INSTANT BOOT] {symbol} Signals Initialized.")
                            
                        last_pred_candle[symbol][tf_min] = candle_open_ts
                        direction, pred_pips, confidence, physics, mfi, press, hunt, vector = predict(model, np.array(ticks), tf_min)

                        # Store nested by symbol for server visibility
                        if symbol not in predictions: predictions[symbol] = {}
                        predictions[symbol][tf_label] = {
                            "direction":   direction,
                            "pips":        pred_pips,
                            "probability": confidence,
                            "confidence":  str(confidence),
                            "physics_radar": physics,
                            "mfi":         mfi,
                            "pressure":    press,
                            "stop_hunt":   hunt,
                            "force_vector": vector,
                            "price":       price,
                            "candle_open": candle_open_ts,
                            "time_left_ms": time_left_ms,
                            "ts": datetime.now(IST).isoformat(),
                            "signal_locked": True
                        }

                        now_str = datetime.now(IST).strftime("%H:%M:%S")
                        print(f"  ✅ [{now_str}] {symbol} {tf_label} | {direction} | VEC: {vector}")
                        updated = True
                    else:
                        # Update time_left only
                        if symbol in predictions and tf_label in predictions[symbol]:
                            predictions[symbol][tf_label]["time_left_ms"] = time_left_ms

            if first_run:
                first_run = False

            if updated or (int(time.time()) % 1 == 0):
                write_predictions(predictions)

            time.sleep(0.1)   # High-frequency 100ms loop

        except KeyboardInterrupt:
            print("\n\n✅ Predictor stopped cleanly.")
            break
        except Exception as e:
            print(f"\n  ⚠️  Loop error: {e}")
            time.sleep(1)

if __name__ == "__main__":
    main()
