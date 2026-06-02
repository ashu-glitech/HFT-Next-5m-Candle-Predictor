from ctrader_open_api import Client, Protobuf, TcpProtocol, EndPoints
from ctrader_open_api.messages.OpenApiCommonMessages_pb2 import *
from ctrader_open_api.messages.OpenApiMessages_pb2 import *
from ctrader_open_api.messages.OpenApiModelMessages_pb2 import *
from twisted.internet import reactor
import json

# ── CREDENTIALS (EXTRACTED DIRECTLY FROM PORTAL) ──────────
# NOTE: The 'l' and 'I' were mixed up in previous attempts.
CLIENT_ID = "23872_nL8DgsN2OiQQL2QwmlRI8hu0jP7K14LPsjKAYPux02Pj1Yk22m"
CLIENT_SECRET = "tzUpwCOS5F7toUO2LeSD1LbxWo95e5tplrZixCUumzGergUixW"
# Using the token from the Playground success
ACCESS_TOKEN = "RRCIj7xTS3hqKmjjT4hwyS-XkghEcKTBvHJLY1yknM8"
ACCOUNT_ID = 9946012

# Standard Demo Endpoint (Pepperstone uses this)
client = Client(EndPoints.PROTOBUF_DEMO_HOST, EndPoints.PROTOBUF_PORT, TcpProtocol)

def onMessageReceived(client, message):
    msg = Protobuf.extract(message)
    print(f"📥 Received: {type(msg).__name__}")
    
    # ── HANDSHAKE FLOW ──
    if isinstance(msg, ProtoOAVersionRes):
        print(f"✅ Protocol Version Match. Authenticating Application...")
        req = ProtoOAApplicationAuthReq()
        req.clientId = CLIENT_ID
        req.clientSecret = CLIENT_SECRET
        client.send(req)
        
    elif isinstance(msg, ProtoOAApplicationAuthRes):
        print("✅ APPLICATION AUTHORIZED. Fetching Account List...")
        req = ProtoOAGetAccountListByAccessTokenReq()
        req.accessToken = ACCESS_TOKEN
        client.send(req)
        
    elif isinstance(msg, ProtoOAGetAccountListByAccessTokenRes):
        print("🔍 Authorized Accounts Found:")
        for account in msg.ctidTraderAccount:
            # Simplified print to avoid attribute errors on different model versions
            print(f"🆔 AccountID: {account.ctidTraderAccountId}")
        
        if not msg.ctidTraderAccount:
            print("❌ No accounts found for this token!")
            reactor.stop()
            return

        # We will use the first one found
        target_account = msg.ctidTraderAccount[0].ctidTraderAccountId
        print(f"🎯 Using Account ID: {target_account}")
        
        # Now we can proceed to authenticate this specific account and get symbols
        print("✅ Account identified. Transitioning to full bridge...")
        # For discovery purposes, we'll stop here and print the ID
        print(f"RESULT_ACCOUNT_ID={target_account}")
        reactor.stop()
        print("🔍 Symbol List Received:")
        symbols = []
        for s in msg.symbol:
            symbols.append({"name": s.symbolName, "id": s.symbolId})
            if s.symbolName in ["EURUSD", "GBPUSD"]:
                print(f"⭐ {s.symbolName}: ID={s.symbolId}")
        
        # Save results for matching
        with open("symbol_ids.json", "w") as f:
            json.dump(symbols, f)
            
        print("--- DISCOVERY COMPLETE ---")
        reactor.stop()
        
    elif isinstance(msg, ProtoOAErrorRes):
        print(f"❌ PROTOCOL ERROR: {msg.errorCode}")
        print(f"   Reason: {msg.description}")
        reactor.stop()

def connected(client):
    print(f"🌐 Connected to {EndPoints.PROTOBUF_DEMO_HOST}. Syncing Version...")
    # cTrader ALWAYS requires ProtoOAVersionReq as the first message
    req = ProtoOAVersionReq()
    client.send(req)

def disconnected(client, reason):
    print(f"🔌 Disconnected: {reason}")
    if reactor.running:
        reactor.stop()

client.setConnectedCallback(connected)
client.setDisconnectedCallback(disconnected)
client.setMessageReceivedCallback(onMessageReceived)

print("Starting Discovery Client...")
client.startService()
reactor.run()
