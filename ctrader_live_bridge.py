from ctrader_open_api import Client, Protobuf, TcpProtocol, EndPoints
from ctrader_open_api.messages.OpenApiCommonMessages_pb2 import *
from ctrader_open_api.messages.OpenApiMessages_pb2 import *
from ctrader_open_api.messages.OpenApiModelMessages_pb2 import *
from twisted.internet import reactor, task
from collections import defaultdict
import json
import time
import os

# ── CREDENTIALS ──────────────────────────────────────────
CLIENT_ID = "23872_nL8DgsN2OiQQL2QwmlRI8hu0jP7K14LPsjKAYPux02Pj1Yk22m"
CLIENT_SECRET = "tzUpwCOS5F7toUO2LeSD1LbxWo95e5tplrZixCUumzGergUixW"
ACCESS_TOKEN = "RRCIj7xTS3hqKmjjT4hwyS-XkghEcKTBvHJLY1yknM8"

# ── CONFIG ────────────────────────────────────────────────
SYMBOLS = {
    1: "EURUSD",
    2: "GBPUSD"
}

# Timeframes to request (minutes -> period enum)
TIMEFRAME_CONFIG = {
    3:    ("3min",  ProtoOATrendbarPeriod.M3),
    5:    ("5min",  ProtoOATrendbarPeriod.M5),
    10:   ("10min", ProtoOATrendbarPeriod.M10),
    1440: ("1day",  ProtoOATrendbarPeriod.D1),
    10080:("1week", ProtoOATrendbarPeriod.W1),
}

# ── STATE ─────────────────────────────────────────────────
ACTIVE_ACCOUNT_ID = None

# Stored historical candles per symbol/timeframe
# Format: candle_store["EURUSD"]["3min"] = [ {time, open, high, low, close}, ... ]
candle_store = defaultdict(lambda: defaultdict(list))

# Live forming candle (current open candle) per symbol per TF
# Format: live_candle["EURUSD"][3] = {open_time, open, high, low, close}
live_candles = defaultdict(dict)

# Latest prices
last_price = {}

client = Client(EndPoints.PROTOBUF_DEMO_HOST, EndPoints.PROTOBUF_PORT, TcpProtocol)

# ── FILE SAVING ───────────────────────────────────────────
def save_candles(symbol, tf_label):
    data = candle_store[symbol][tf_label]
    if not data:
        return
    filename = f"candles_{symbol.lower()}_{tf_label}.json"
    with open(filename, "w") as f:
        json.dump(data, f)

def get_candle_open_time(timestamp_ms, tf_minutes):
    """Get the open time of the candle this timestamp belongs to."""
    tf_ms = tf_minutes * 60 * 1000
    return (timestamp_ms // tf_ms) * tf_ms

def update_live_candle(symbol, price, timestamp_ms):
    """Update live forming candles for all short timeframes from a new tick."""
    last_price[symbol] = price

    for tf_min, (tf_label, _) in TIMEFRAME_CONFIG.items():
        if tf_min >= 1440:  # Skip D1/W1 — they update rarely
            continue

        open_time = get_candle_open_time(timestamp_ms, tf_min)
        lc = live_candles[symbol].get(tf_min)

        if lc is None or lc["time"] != open_time:
            # New candle started — push old one to history
            if lc is not None:
                # Add completed candle to store
                candle_store[symbol][tf_label].append({
                    "time": lc["time"],
                    "open": lc["open"],
                    "high": lc["high"],
                    "low":  lc["low"],
                    "close": lc["close"]
                })
                # Keep only last 500 candles
                if len(candle_store[symbol][tf_label]) > 500:
                    candle_store[symbol][tf_label] = candle_store[symbol][tf_label][-500:]
            
            # Start fresh candle
            live_candles[symbol][tf_min] = {
                "time": open_time,
                "open": price,
                "high": price,
                "low":  price,
                "close": price
            }
        else:
            # Update existing candle
            lc["high"]  = max(lc["high"], price)
            lc["low"]   = min(lc["low"], price)
            lc["close"] = price

    # Flush live candles into file (append without committing)
    flush_all(symbol)

def flush_all(symbol):
    """Write all candles + current live candle to JSON files."""
    for tf_min, (tf_label, _) in TIMEFRAME_CONFIG.items():
        if tf_min >= 1440:
            continue
        lc = live_candles[symbol].get(tf_min)
        data = list(candle_store[symbol][tf_label])
        if lc:
            # Replace last candle if same time, or append
            if data and data[-1]["time"] == lc["time"]:
                data[-1] = {
                    "time": lc["time"],
                    "open": lc["open"], "high": lc["high"],
                    "low": lc["low"],   "close": lc["close"]
                }
            else:
                data.append({
                    "time": lc["time"],
                    "open": lc["open"], "high": lc["high"],
                    "low": lc["low"],   "close": lc["close"]
                })
        filename = f"candles_{symbol.lower()}_{tf_label}.json"
        with open(filename, "w") as f:
            # Convert time to milliseconds format the frontend expects
            out = [{"time": c["time"], "open": c["open"], "high": c["high"], "low": c["low"], "close": c["close"]} for c in data]
            json.dump(out, f)

# ── CTRADER MESSAGES ──────────────────────────────────────
def onMessageReceived(client, message):
    global ACTIVE_ACCOUNT_ID
    msg = Protobuf.extract(message)

    if isinstance(msg, ProtoOAVersionRes):
        req = ProtoOAApplicationAuthReq()
        req.clientId = CLIENT_ID
        req.clientSecret = CLIENT_SECRET
        client.send(req)

    elif isinstance(msg, ProtoOAApplicationAuthRes):
        print("✅ App Authenticated.")
        req = ProtoOAGetAccountListByAccessTokenReq()
        req.accessToken = ACCESS_TOKEN
        client.send(req)

    elif isinstance(msg, ProtoOAGetAccountListByAccessTokenRes):
        if not msg.ctidTraderAccount:
            print("❌ No accounts found!")
            reactor.stop()
            return
        ACTIVE_ACCOUNT_ID = msg.ctidTraderAccount[0].ctidTraderAccountId
        print(f"✅ Found Account ID: {ACTIVE_ACCOUNT_ID}")
        req = ProtoOAAccountAuthReq()
        req.ctidTraderAccountId = ACTIVE_ACCOUNT_ID
        req.accessToken = ACCESS_TOKEN
        client.send(req)

    elif isinstance(msg, ProtoOAAccountAuthRes):
        print(f"✅ Account {ACTIVE_ACCOUNT_ID} Authorized.")

        for sid in SYMBOLS:
            # Subscribe to live spots
            req = ProtoOASubscribeSpotsReq()
            req.ctidTraderAccountId = ACTIVE_ACCOUNT_ID
            req.symbolId.append(sid)
            client.send(req)
            print(f"📡 Subscribed to {SYMBOLS[sid]} live ticks")

            # Request historical data for ALL timeframes
            now_ms = int(time.time() * 1000)
            for tf_min, (tf_label, period_enum) in TIMEFRAME_CONFIG.items():
                req_tf = ProtoOAGetTrendbarsReq()
                req_tf.ctidTraderAccountId = ACTIVE_ACCOUNT_ID
                req_tf.symbolId = sid
                req_tf.period = period_enum

                if tf_min <= 10:
                    # Short TFs: get last 3 days
                    req_tf.fromTimestamp = now_ms - int(3 * 24 * 60 * 60 * 1000)
                elif tf_min == 1440:
                    # D1: last 1 year
                    req_tf.fromTimestamp = now_ms - int(365 * 24 * 60 * 60 * 1000)
                else:
                    # W1: last 5 years
                    req_tf.fromTimestamp = now_ms - int(5 * 365 * 24 * 60 * 60 * 1000)

                req_tf.toTimestamp = now_ms
                client.send(req_tf)
                print(f"📥 Requested {tf_label} history for {SYMBOLS[sid]}")

    elif isinstance(msg, ProtoOASpotEvent):
        symbol = SYMBOLS.get(msg.symbolId)
        if symbol and msg.bid:
            price = msg.bid / 100000.0
            ts_ms = int(time.time() * 1000)
            update_live_candle(symbol, price, ts_ms)
            print(f"💹 {symbol}: {price:.5f}", end="\r")

    elif isinstance(msg, ProtoOAGetTrendbarsRes):
        symbol = SYMBOLS.get(msg.symbolId)
        if not symbol:
            return

        period_map = {v[1]: (v[0], k) for k, v in TIMEFRAME_CONFIG.items()}
        info = period_map.get(msg.period)
        if not info:
            return

        tf_label, tf_min = info
        candles = []
        for b in msg.trendbar:
            low    = b.low / 100000.0
            open_p = low + (b.deltaOpen / 100000.0)
            high_p = low + (b.deltaHigh / 100000.0)
            close_p= low + (b.deltaClose / 100000.0)
            ts_ms  = b.utcTimestampInMinutes * 60 * 1000
            candles.append({
                "time":  ts_ms,
                "open":  open_p,
                "high":  high_p,
                "low":   low,
                "close": close_p
            })

        candle_store[symbol][tf_label] = candles
        save_candles(symbol, tf_label)
        print(f"✅ {symbol} {tf_label}: {len(candles)} historical candles saved")

    elif isinstance(msg, ProtoOAErrorRes):
        print(f"❌ ERROR: {msg.errorCode} - {msg.description}")

# ── CONNECTION ────────────────────────────────────────────
def connected(client):
    print("🌐 Connected to cTrader API")
    req = ProtoOAVersionReq()
    client.send(req)

def disconnected(client, reason):
    print(f"🔌 Disconnected: {reason}. Reconnecting in 5s...")
    reactor.callLater(5, client.startService)

client.setConnectedCallback(connected)
client.setDisconnectedCallback(disconnected)
client.setMessageReceivedCallback(onMessageReceived)

print("🚀 STARTING LIVE BRIDGE (Real OHLC Candles)...")
client.startService()
reactor.run()
