"""
🚀 CTRADER ENGINE V2
═══════════════════════════════════════════════════════
Pure cTrader API Logic. Writes to JSON files for the API server.
Runs in a dedicated process to avoid macOS network conflicts.
═══════════════════════════════════════════════════════
"""
import json
import os
import time
import threading
import logging

# 📊 LOGGING
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger("cTraderEngine")

from collections import defaultdict, deque
import numpy as np
import torch
import torch.nn as nn
from ctrader_open_api import Client, Protobuf, TcpProtocol, EndPoints
from ctrader_open_api.messages.OpenApiCommonMessages_pb2 import *
from ctrader_open_api.messages.OpenApiMessages_pb2 import *
from ctrader_open_api.messages.OpenApiModelMessages_pb2 import *
from twisted.internet import reactor

# ⚙️ CONFIG
CLIENT_ID = "23872_nL8DgsN2OiQQL2QwmlRI8hu0jP7K14LPsjKAYPux02Pj1Yk22m"
CLIENT_SECRET = "tzUpwCOS5F7toUO2LeSD1LbxWo95e5tplrZixCUumzGergUixW"
ACCESS_TOKEN = "u_0YxW-N8qIWTQR_IFiI3LnmFvkQET_54pLIDnoyHZo"

SYMBOLS = {1: "EURUSD", 2: "GBPUSD"}
WINDOW_SIZE = 60
TIMEFRAME_CONFIG = {
    3: "3min",
    5: "5min"
}

# 🧠 BRAINS
class TradingTransformerV1(nn.Module):
    def __init__(self, d_model=64, nhead=4, num_layers=3):
        super().__init__()
        self.map = nn.Linear(1, d_model)
        layer = nn.TransformerEncoderLayer(d_model, nhead, 256, batch_first=True)
        self.tf = nn.TransformerEncoder(layer, num_layers)
        self.out = nn.Linear(d_model, 1)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        x = self.map(x.unsqueeze(-1))
        return self.sigmoid(self.out(self.tf(x)[:, -1, :]))

class PipsTransformerV2(nn.Module):
    def __init__(self, d_model=128, nhead=8, layers=4):
        super().__init__()
        self.map = nn.Linear(1, d_model)
        layer = nn.TransformerEncoderLayer(d_model, nhead, d_model * 4, batch_first=True)
        self.tf = nn.TransformerEncoder(layer, layers)
        self.out = nn.Linear(d_model, 1)
    def forward(self, x):
        x = self.map(x.unsqueeze(-1))
        return self.out(self.tf(x)[:, -1, :])

# STATE
live_candles = defaultdict(dict)
candle_store = defaultdict(lambda: defaultdict(list))
price_histories = defaultdict(lambda: deque(maxlen=WINDOW_SIZE + 1))
order_books = defaultdict(lambda: {"bids": {}, "asks": {}})
snapshot_buffer = defaultdict(list)
last_snapshot_time = defaultdict(int)
neural_pulse = {"direction": "NEUTRAL", "probability": 50.0, "pips": 0.0, "timestamp": "--:--:--"}

model_v1 = TradingTransformerV1()
model_v2 = PipsTransformerV2()

def load_brains():
    try:
        model_v1.load_state_dict(torch.load("neural_forex_brain.pth", map_location="cpu"))
        model_v1.eval()
        model_v2.load_state_dict(torch.load("neural_forex_v2_pips.pth", map_location="cpu"))
        model_v2.eval()
        print("🧠 Brains Loaded Successfully")
    except Exception as e:
        print(f"⚠️ Brain Load Error: {e}")

def atomic_write(filename, data):
    try:
        temp_file = filename + ".tmp"
        with open(temp_file, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(temp_file, filename)
    except Exception as e:
        logger.error(f"Failed to write {filename}: {e}")

def save_pulse():
    atomic_write("neural_pulse_latest.json", neural_pulse)
    atomic_write("live_candles.json", live_candles)

def update_candles(symbol, price, ts_ms):
    for tf_min, tf_label in TIMEFRAME_CONFIG.items():
        open_time = (ts_ms // (tf_min * 60 * 1000)) * (tf_min * 60 * 1000)
        lc = live_candles[symbol].get(tf_min)
        if not lc or lc["time"] != open_time:
            live_candles[symbol][tf_min] = {"time": open_time, "open": price, "high": price, "low": price, "close": price}
        else:
            lc["high"] = max(lc["high"], price)
            lc["low"] = min(lc["low"], price)
            lc["close"] = price

def run_prediction(symbol, price):
    global neural_pulse
    history = price_histories[symbol]
    history.append(price)
    if len(history) < WINDOW_SIZE + 1: return

    raw = list(history)
    try:
        v1_in = torch.tensor((np.array(raw[1:]) - np.mean(raw[1:]))/(np.std(raw[1:])+1e-8), dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            p_raw = model_v1(v1_in).item()
        
        returns = [(raw[i]-raw[i-1])/raw[i-1]*10000 for i in range(1, len(raw))]
        v2_in = torch.tensor(returns, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            pips = model_v2(v2_in).item()

        neural_pulse = {
            "direction": "UP" if p_raw > 0.52 else "DOWN" if p_raw < 0.48 else "NEUTRAL",
            "probability": round((p_raw if p_raw > 0.5 else 1-p_raw)*100, 1),
            "pips": round(float(pips), 4),
            "timestamp": time.strftime("%H:%M:%S"),
            "price": price
        }
        save_pulse()
    except Exception as e:
        print(f"Prediction Error: {e}")

def on_message(client, message):
    msg = Protobuf.extract(message)
    
    if isinstance(msg, ProtoOAVersionRes):
        req = ProtoOAApplicationAuthReq()
        req.clientId, req.clientSecret = CLIENT_ID, CLIENT_SECRET
        client.send(req)
        
    elif isinstance(msg, ProtoOAApplicationAuthRes):
        req = ProtoOAGetAccountListByAccessTokenReq()
        req.accessToken = ACCESS_TOKEN
        client.send(req)
        
    elif isinstance(msg, ProtoOAGetAccountListByAccessTokenRes):
        acc_id = msg.ctidTraderAccount[0].ctidTraderAccountId
        req = ProtoOAAccountAuthReq()
        req.ctidTraderAccountId, req.accessToken = acc_id, ACCESS_TOKEN
        client.send(req)
        
    elif isinstance(msg, ProtoOAAccountAuthRes):
        print("✅ Authorized. Setting up subscriptions...")
        acc_id = msg.ctidTraderAccountId
        for sid in SYMBOLS:
            # Subscribe Ticks
            req = ProtoOASubscribeSpotsReq()
            req.ctidTraderAccountId = acc_id
            req.symbolId.append(sid)
            client.send(req)
            # Subscribe DOM
            req_dom = ProtoOASubscribeDepthQuotesReq()
            req_dom.ctidTraderAccountId = acc_id
            req_dom.symbolId.append(sid)
            client.send(req_dom)
            print(f"📡 Subscribed to {SYMBOLS[sid]}")
        logger.info("ENGINE fully authorized and streaming.")

    elif isinstance(msg, ProtoOASpotEvent):
        symbol = SYMBOLS.get(msg.symbolId)
        if symbol and msg.bid:
            price = msg.bid / 100000.0
            ts_ms = int(time.time() * 1000)
            print(f"⚡ {symbol} Tick: {price}")
            update_candles(symbol, price, ts_ms)
            run_prediction(symbol, price)

    elif isinstance(msg, ProtoOADepthEvent):
        symbol = SYMBOLS.get(msg.symbolId)
        if not symbol: return
        book = order_books[symbol]
        for q in msg.newQuotes:
            if q.HasField("bid"): book["bids"][q.bid] = q.size
            if q.HasField("ask"): book["asks"][q.ask] = q.size
        for p in msg.deletedQuotes:
            book["bids"].pop(p, None)
            book["asks"].pop(p, None)

load_brains()
client = Client(EndPoints.PROTOBUF_DEMO_HOST, EndPoints.PROTOBUF_PORT, TcpProtocol)
client.setConnectedCallback(lambda c: c.send(ProtoOAVersionReq()))
client.setMessageReceivedCallback(on_message)
client.setDisconnectedCallback(lambda c, r: (print(f"🔌 Disconnected: {r}. Restarting..."), reactor.callLater(5, c.startService)))

logger.info("📡 Starting ENGINE V2 (Background Mode)...")
client.startService()
reactor.run()
