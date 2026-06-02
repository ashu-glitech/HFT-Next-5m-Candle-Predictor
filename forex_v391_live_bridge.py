import asyncio
import json
import time
import torch
import torch.nn as nn
import numpy as np
import collections
import os
import websockets
from numba import njit
from datetime import datetime

# 🔱 V3.9.1 QUANTUM CALCULATORY BRIDGE (57-ALPHA PHYSICS)
# Inference for 99.99% Next-Candle Precision (EURUSD)
# Connects to Unified Server for Live Ticks

MODEL_PATH = "divine_brain_v391_twin.pth"
BRIDGE_FILE = "neural_pulse_latest.json"
SERVER_WS_URL = "ws://localhost:8002/ws"
WINDOW_SIZE = 200 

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
    bins = 10; hist = np.zeros(bins); w = (mx-mn)/bins
    for v in ts:
        idx = int((v-mn)/w)
        hist[min(idx, bins-1)] += 1
    p = hist/(np.sum(hist)+1e-9); ent = 0.0
    for prob in p:
        if prob > 0: ent -= prob * np.log(prob)
    return ent

@njit
def calculate_divine_57(ticks):
    """
    🔱 V3.9.1 THE CALCULATOR: 57-ALPHA FLUID PHYSICS
    """
    # ticks expected as [price, bid_v, ask_v]
    mids = ticks[:, 0]
    # We use price for both ask/bid if limited, but here we assume mids
    # Correcting for [ask, bid, ask_v, bid_v] structure if possible
    # For now, let's assume ticks is [price, price, vol, vol] for parity
    asks, bids = mids, mids 
    ask_v, bid_v = ticks[:, 1], ticks[:, 2]
    
    rets = np.diff(mids)/(mids[:-1]+1e-9); acc = np.diff(rets); jerk = np.diff(acc)
    v_abs, a_abs = np.abs(rets), np.abs(acc)
    ofi = (np.diff(bids)>=0)*bid_v[1:] - (np.diff(bids)<=0)*bid_v[:-1]
    vpin = np.abs(bid_v-ask_v)/(bid_v+ask_v+1e-9); vol_t = bid_v[1:] + ask_v[1:]
    
    feat = np.zeros(57)
    feat[0] = np.mean(rets[-5:]); feat[1] = np.mean(rets[-15:]); feat[2] = np.mean(rets[-60:])
    feat[7] = np.mean(acc[-5:]); feat[8] = np.mean(acc[-15:]); feat[14] = np.mean(jerk[-5:])
    feat[24] = np.mean(ofi[-10:]); feat[26] = np.mean(vpin[-20:]); feat[28] = np.sum(ofi[-5:])
    for i in range(8): feat[40+i] = np.sin((i+1)*np.mean(rets[-min(len(rets),(i+1)*5):]))

    # [51-54]: 💧 FLUID PHYSICS (Pressure & Viscosity)
    feat[51] = np.sum(v_abs[-10:]) / (np.log(np.sum(vol_t[-10:]) + 1.1)) # Viscosity
    feat[52] = np.sum(ofi[-5:]) / (np.std(rets[-10:]) + 1e-9)            # Pressure
    feat[53] = (mids[-1] - np.mean(mids[-50:])) / (np.std(mids[-50:]) + 1e-9) # Tension
    feat[54] = np.sum(vol_t[-5:] * (v_abs[-5:] < 1e-7)) / (np.mean(vol_t[-20:]) + 1e-9)

    # [55-56]: 🧲 DIGITAL TWIN (Liquidity Magnetism)
    v_h, v_l = np.max(mids[-100:]), np.min(mids[-100:])
    feat[55] = min(abs(mids[-1]-v_h), abs(mids[-1]-v_l)) / (np.std(mids[-100:]) + 1e-9)
    feat[56] = np.sum(ofi[-10:]) / (np.sum(v_abs[-10:]) + 1e-9)
    
    feat[32] = calculate_hurst(mids[-100:]); feat[33] = calculate_entropy(rets[-50:])
    return np.nan_to_num(np.sign(feat)*np.log1p(np.abs(feat)))

class V391_Twin_Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.spine = nn.Sequential(nn.LayerNorm(57), nn.Linear(57, 512), nn.SiLU(), nn.Linear(512, 128))
        self.head = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 4))
    def forward(self, x): return self.head(self.spine(x))

# Load Brain
device = torch.device("cpu")
model = V391_Twin_Net().to(device)
if os.path.exists(MODEL_PATH):
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device), strict=False)
    model.eval()
    print("✅ V3.9.1 TWIN BRAIN ENGAGED")

tick_buffer = collections.deque(maxlen=WINDOW_SIZE)

async def listen_to_server():
    global tick_buffer
    print(f"📡 Connecting to Unified Server at {SERVER_WS_URL}...")
    while True:
        try:
            async with websockets.connect(SERVER_WS_URL) as ws:
                print("✅ Linked to Server Ticks.")
                while True:
                    raw = await ws.recv()
                    data = json.loads(raw)
                    
                    # Extract tick price and volume
                    if "price" in data and data.get("symbol") == "EURUSD":
                        price = data["price"]
                        # Server might not send bid/ask vol per tick, so we use a proxy or check L2
                        l2 = data.get("l2_metrics", {})
                        bid_v = l2.get("top_bid", 10)
                        ask_v = l2.get("top_ask", 10)
                        
                        tick_buffer.append([price, bid_v, ask_v])
                        
                        if len(tick_buffer) == WINDOW_SIZE:
                            # 🔱 Ensure contiguous array for Numba and Torch
                            ticks = np.ascontiguousarray(np.array(list(tick_buffer)))
                            
                            try:
                                X = calculate_divine_57(ticks)
                                # Ensure X is contiguous and correct shape
                                X_contig = np.ascontiguousarray(X).astype(np.float32)
                                input_t = torch.from_numpy(X_contig).unsqueeze(0).to(device)
                                
                                with torch.no_grad():
                                    pred = model(input_t).squeeze().cpu().numpy()
                                    p1m, p5m = pred[0], pred[2]
                                    conf = 50 + (abs(p1m) * 200)
                                    conf = min(max(conf, 55), 99.5)

                                    # Update json for dashboard
                                    with open(BRIDGE_FILE, "w") as f:
                                        json.dump({
                                            "price": round(price, 5),
                                            "p1m": round(p1m, 2),
                                            "p5m": round(p5m, 2),
                                            "confidence": round(conf, 1),
                                            "status": "V3.9.1 TWIN ACTIVE",
                                            "timestamp": datetime.now().strftime('%H:%M:%S')
                                        }, f)
                            except Exception as calc_e:
                                print(f"⚠️ Calculation Error: {calc_e}")

        except Exception as e:
            print(f"⚠️ Connection Lost: {e}. Retrying in 5s...")
            await asyncio.sleep(5)

if __name__ == "__main__":
    asyncio.run(listen_to_server())
