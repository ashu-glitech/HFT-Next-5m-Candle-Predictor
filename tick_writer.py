"""
╔══════════════════════════════════════════════════════════╗
║  🔱 TICK WRITER — Divine Oracle V3.9.2                  ║
║  One job: Connect to cTrader ONCE, stream live ticks     ║
║  24/7 and save last 200 to live_ticks.json               ║
╚══════════════════════════════════════════════════════════╝
Run: python3 tick_writer.py
"""

import os, json, time
from collections import deque
from dotenv import load_dotenv

load_dotenv()

# ── Config ──────────────────────────────────────────────
CLIENT_ID      = os.getenv("CTRADER_CLIENT_ID")
CLIENT_SECRET  = os.getenv("CTRADER_CLIENT_SECRET")
ACCESS_TOKEN   = os.getenv("CTRADER_ACCESS_TOKEN")
ACCOUNT_ID     = int(os.getenv("CTRADER_ACCOUNT_ID", "46809331"))

TARGET_SYMBOLS = ["EURUSD", "GBPUSD", "DXY"]
WINDOW_SIZE    = 200
TICK_FILE      = "live_ticks.json"
BID            = 1      # ProtoOATickDataType BID

# ── In-memory tick buffer ────────────────────────────────
tick_buffer = {sym: deque(maxlen=WINDOW_SIZE) for sym in TARGET_SYMBOLS}
last_price  = {}
SYMBOLS     = {}          # {id → "NAME"}
active_account_id = None

# ── cTrader imports ──────────────────────────────────────
try:
    from ctrader_open_api import Client, Protobuf, TcpProtocol, EndPoints
    from ctrader_open_api.messages.OpenApiCommonMessages_pb2 import *
    from ctrader_open_api.messages.OpenApiMessages_pb2 import *
    from ctrader_open_api.messages.OpenApiModelMessages_pb2 import *
    from twisted.internet import reactor as twisted_reactor
    print("✅ cTrader library loaded")
except ImportError as e:
    print(f"❌ cTrader library missing: {e}")
    exit(1)

# ── Flush buffer to disk ─────────────────────────────────
def flush_to_disk():
    try:
        data = {
            sym: {
                "ticks": list(tick_buffer[sym]),
                "price": last_price.get(sym, 0.0),
                "ts":    int(time.time() * 1000),
                "count": len(tick_buffer[sym])
            }
            for sym in TARGET_SYMBOLS
        }
        with open(TICK_FILE, "w") as f:
            json.dump(data, f)
    except Exception as e:
        print(f"⚠️  Flush error: {e}")

# ── Message Handler ──────────────────────────────────────
def on_message(client, message):
    global active_account_id
    # 🔑 Critical: decode the raw protobuf message first
    msg = Protobuf.extract(message)

    if isinstance(msg, ProtoHeartbeatEvent):
        return   # Keep-alive ping, ignore

    elif isinstance(msg, ProtoOAVersionRes):
        req = ProtoOAApplicationAuthReq()
        req.clientId     = CLIENT_ID
        req.clientSecret = CLIENT_SECRET
        client.send(req).addErrback(lambda f: print(f"  ⚠️ Auth err: {f.value}"))

    elif isinstance(msg, ProtoOAApplicationAuthRes):
        print("✅ App Authenticated")
        req = ProtoOAGetAccountListByAccessTokenReq()
        req.accessToken = ACCESS_TOKEN
        client.send(req).addErrback(lambda f: None)

    elif isinstance(msg, ProtoOAGetAccountListByAccessTokenRes):
        for acc in msg.ctidTraderAccount:
            if acc.ctidTraderAccountId == ACCOUNT_ID:
                active_account_id = acc.ctidTraderAccountId
                print(f"✅ Account Found: {active_account_id}")
                req = ProtoOAAccountAuthReq()
                req.ctidTraderAccountId = active_account_id
                req.accessToken = ACCESS_TOKEN
                client.send(req).addErrback(lambda f: None)
                break

    elif isinstance(msg, ProtoOAAccountAuthRes):
        print("✅ Account Authorised — discovering symbols...")
        req = ProtoOASymbolsListReq()
        req.ctidTraderAccountId = active_account_id
        client.send(req).addErrback(lambda f: None)

    elif isinstance(msg, ProtoOASymbolsListRes):
        mapped = set()
        for sym in msg.symbol:
            name = sym.symbolName.upper()
            for target in TARGET_SYMBOLS:
                if target in name and target not in mapped:
                    SYMBOLS[sym.symbolId] = target
                    mapped.add(target)
                    print(f"  🎯 Mapped: {sym.symbolName} → {target}")

        delay = 2.0
        for sid, name in SYMBOLS.items():
            req = ProtoOASubscribeSpotsReq()
            req.ctidTraderAccountId = active_account_id
            req.symbolId.append(sid)
            twisted_reactor.callLater(
                delay, lambda r=req: client.send(r).addErrback(lambda f: None)
            )
            print(f"  📡 Subscribing to {name} in {delay}s")
            delay += 3.0

    elif isinstance(msg, ProtoOASpotEvent):
        symbol = SYMBOLS.get(msg.symbolId)
        if not symbol: return

        raw_p = msg.bid or msg.ask
        if not raw_p: return
        divisor = 1000.0 if symbol == "DXY" else 100000.0
        price   = raw_p / divisor
        bid_p   = (msg.bid / divisor) if msg.bid else price
        ask_p   = (msg.ask / divisor) if msg.ask else price

        tick_buffer[symbol].append([bid_p, ask_p, 10.0, 10.0])
        last_price[symbol] = price

        # Flush to disk on every EURUSD tick
        if symbol == "EURUSD":
            flush_to_disk()
            count = len(tick_buffer[symbol])
            if count % 50 == 0:
                print(f"  📦 EURUSD: {count}/{WINDOW_SIZE} ticks | price={price:.5f}")

    elif isinstance(msg, ProtoOAErrorRes):
        print(f"  ❌ cTrader Error: {msg.description}")


def errback_handler(failure):
    """Suppress Deferred timeout errors (they are non-fatal)."""
    err = str(failure.value)
    if "TimeoutError" not in err and "CancelledError" not in err:
        print(f"  ⚠️  cTrader: {err}")


def on_connected(client):
    print("🌐 Connected to cTrader API")
    req = ProtoOAVersionReq()
    client.send(req).addErrback(errback_handler)


def on_disconnected(client, reason):
    print(f"🔌 Disconnected. Reconnecting in 5s...")
    # Reuse the SAME client — don't create a new one
    twisted_reactor.callLater(5, client.startService)


if __name__ == "__main__":
    print("""
╔══════════════════════════════════════════════════════════╗
║  🔱 TICK WRITER — Divine Oracle V3.9.2                  ║
║  Streaming live ticks → live_ticks.json (24/7)          ║
╚══════════════════════════════════════════════════════════╝
""")
    client = Client(EndPoints.PROTOBUF_DEMO_HOST, EndPoints.PROTOBUF_PORT, TcpProtocol)
    client.setConnectedCallback(on_connected)
    client.setDisconnectedCallback(on_disconnected)
    client.setMessageReceivedCallback(on_message)
    client.startService()
    twisted_reactor.run()
