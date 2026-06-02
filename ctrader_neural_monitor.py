import torch
import torch.nn as nn
import numpy as np
import time
import math
from collections import deque
from ctrader_open_api import Client, Protobuf, TcpProtocol, EndPoints
from ctrader_open_api.messages.OpenApiCommonMessages_pb2 import *
from ctrader_open_api.messages.OpenApiMessages_pb2 import *
from ctrader_open_api.messages.OpenApiModelMessages_pb2 import *
from twisted.internet import reactor

# ── CREDENTIALS ──────────────────────────────────────────
CLIENT_ID = "23872_nL8DgsN2OiQQL2QwmlRI8hu0jP7K14LPsjKAYPux02Pj1Yk22m"
CLIENT_SECRET = "tzUpwCOS5F7toUO2LeSD1LbxWo95e5tplrZixCUumzGergUixW"
ACCESS_TOKEN = "RRCIj7xTS3hqKmjjT4hwyS-XkghEcKTBvHJLY1yknM8"

# ── CONFIG ───────────────────────────────────────────────
SYMBOL_ID = 1  # EURUSD
WINDOW_SIZE = 60
DEVICE = torch.device("cpu")

# ── BRAIN V1 ARCHITECTURE (Classification) ──────────────
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))
        self.dropout = nn.Dropout(p=dropout)
    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)

class TradingTransformerV1(nn.Module):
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
        return self.sigmoid(self.out(output[:, -1, :]))

# ── BRAIN V2 ARCHITECTURE (Pips Regression) ─────────────
class PipsTransformerV2(nn.Module):
    def __init__(self, d_model=128, nhead=8, layers=4):
        super().__init__()
        self.map = nn.Linear(1, d_model)
        layer = nn.TransformerEncoderLayer(d_model, nhead, d_model*4, batch_first=True)
        self.tf = nn.TransformerEncoder(layer, layers)
        self.out = nn.Linear(d_model, 1)
    def forward(self, x):
        x = self.map(x.unsqueeze(-1))
        return self.out(self.tf(x)[:, -1, :])

# ── INITIALIZATION ───────────────────────────────────────
print("🧠 Initializing Neural Brains...")
model_v1 = TradingTransformerV1()
model_v2 = PipsTransformerV2()

try:
    model_v1.load_state_dict(torch.load("neural_forex_brain.pth", map_location=DEVICE))
    model_v2.load_state_dict(torch.load("neural_forex_v2_pips.pth", map_location=DEVICE))
    model_v1.eval()
    model_v2.eval()
    print("✅ V1 & V2 Models Loaded Successfully.")
except Exception as e:
    print(f"❌ Error loading models: {e}")
    exit()

# ── STATE ───────────────────────────────────────────────
price_history = deque(maxlen=WINDOW_SIZE + 1)
client = Client(EndPoints.PROTOBUF_DEMO_HOST, EndPoints.PROTOBUF_PORT, TcpProtocol)

def onMessageReceived(client, message):
    msg = Protobuf.extract(message)
    
    if isinstance(msg, ProtoOAVersionRes):
        req = ProtoOAApplicationAuthReq()
        req.clientId = CLIENT_ID
        req.clientSecret = CLIENT_SECRET
        client.send(req)
        
    elif isinstance(msg, ProtoOAApplicationAuthRes):
        req = ProtoOAGetAccountListByAccessTokenReq()
        req.accessToken = ACCESS_TOKEN
        client.send(req)
        
    elif isinstance(msg, ProtoOAGetAccountListByAccessTokenRes):
        target_account = msg.ctidTraderAccount[0].ctidTraderAccountId
        req = ProtoOAAccountAuthReq()
        req.ctidTraderAccountId = target_account
        req.accessToken = ACCESS_TOKEN
        client.send(req)
        
    elif isinstance(msg, ProtoOAAccountAuthRes):
        print(f"✅ Authenticated. Monitoring EURUSD Ticks...")
        req = ProtoOASubscribeSpotsReq()
        req.ctidTraderAccountId = msg.ctidTraderAccountId
        req.symbolId.append(SYMBOL_ID)
        client.send(req)
        
    elif isinstance(msg, ProtoOASpotEvent):
        if msg.symbolId == SYMBOL_ID and msg.bid:
            price = msg.bid / 100000.0
            process_tick(price)

def process_tick(price):
    price_history.append(price)
    
    if len(price_history) < WINDOW_SIZE + 1:
        print(f"📡 Building Feed... ({len(price_history)-1}/{WINDOW_SIZE})", end="\r")
        return

    # ── Prepare Inputs ──
    raw_prices = list(price_history)
    
    # Calculate returns for V2 (Pct change * 10000)
    returns = [(raw_prices[i] - raw_prices[i-1])/raw_prices[i-1] * 10000 for i in range(1, len(raw_prices))]
    v2_input = torch.tensor(returns, dtype=torch.float32).unsqueeze(0)

    # Standardize prices for V1
    v1_prices = np.array(raw_prices[1:], dtype=np.float32)
    v1_norm = (v1_prices - v1_prices.mean()) / (v1_prices.std() + 1e-8)
    v1_input = torch.tensor(v1_norm).unsqueeze(0)

    with torch.no_grad():
        # Direction Logic (V1)
        prob = model_v1(v1_input).item()
        direction = "🟢 BULLSH" if prob > 0.52 else "🔴 BEARISH" if prob < 0.48 else "⚪ NEUTRAL"
        conf = prob if prob > 0.5 else (1 - prob)

        # Intensity Logic (V2)
        pips = model_v2(v2_input).item()

    # Console Alert
    ts = time.strftime('%H:%M:%S')
    print(f"[{ts}] EURUSD: {price:.5f} | Signal: {direction} ({conf*100:.1f}%) | Intensity: {pips:+.4f} Pips")

    # Save to dashboard bridge file
    import json
    with open("neural_pulse_latest.json", "w") as f:
        json.dump({
            "direction": "UP" if prob > 0.52 else "DOWN" if prob < 0.48 else "NEUTRAL",
            "probability": round(conf * 100, 1),
            "predicted_pips": round(float(pips), 4),
            "pips": round(float(pips), 4), # Keep for safety
            "timestamp": ts
        }, f)

def connected(client):
    req = ProtoOAVersionReq()
    client.send(req)

def disconnected(client, reason):
    print(f"🔌 Reconnecting in 5s... ({reason})")
    reactor.callLater(5, client.startService)

client.setConnectedCallback(connected)
client.setDisconnectedCallback(disconnected)
client.setMessageReceivedCallback(onMessageReceived)

print("\n🚀 NEURAL LIVE SCANNER: ACTIVE")
client.startService()
reactor.run()
