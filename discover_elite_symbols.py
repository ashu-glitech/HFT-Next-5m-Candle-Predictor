from ctrader_open_api import Client, Protobuf, TcpProtocol, EndPoints
from ctrader_open_api.messages.OpenApiCommonMessages_pb2 import *
from ctrader_open_api.messages.OpenApiMessages_pb2 import *
from ctrader_open_api.messages.OpenApiModelMessages_pb2 import *
from twisted.internet import reactor
import json

# ── CREDENTIALS (FROM YOUR WORKSPACE) ──────────
CLIENT_ID = "23872_nL8DgsN2OiQQL2QwmlRI8hu0jP7K14LPsjKAYPux02Pj1Yk22m"
CLIENT_SECRET = "tzUpwCOS5F7toUO2LeSD1LbxWo95e5tplrZixCUumzGergUixW"
ACCESS_TOKEN = "u_0YxW-N8qIWTQR_IFiI3LnmFvkQET_54pLIDnoyHZo"

# Connect to Demo Endpoint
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
        if not msg.ctidTraderAccount:
            print("❌ No accounts found!")
            reactor.stop()
            return
            
        target_account = msg.ctidTraderAccount[0].ctidTraderAccountId
        print(f"🎯 Authenticating Account ID: {target_account}")
        
        req = ProtoOAAccountAuthReq()
        req.ctidTraderAccountId = target_account
        req.accessToken = ACCESS_TOKEN
        client.send(req)
        
    elif isinstance(msg, ProtoOAAccountAuthRes):
        print("✅ Account Authenticated. Fetching ALL symbols...")
        # Now fetch the actual list of symbols for this account
        req = ProtoOASymbolsListReq()
        req.ctidTraderAccountId = msg.ctidTraderAccountId
        client.send(req)
        
    elif isinstance(msg, ProtoOASymbolsListRes):
        print("\n🔎 --- ELITE SYMBOL DISCOVERY ---")
        elite_hits = []
        
        keywords = ["USDX", "DXY", "VIX", "VOL", "GOLD", "XAU", "SPX", "500", "US30", "NAS100", "OIL", "WTI", "DE10", "US10", "DXY"]
        
        for s in msg.symbol:
            name = s.symbolName.upper()
            # Check for matches
            if any(k in name for k in keywords):
                elite_hits.append({"name": s.symbolName, "id": s.symbolId})
                print(f"⭐ FOUND: {s.symbolName} (ID: {s.symbolId})")
        
        if not elite_hits:
            print("⚠️ No direct macro matches found in this broker's list.")
            # Print a few standard ones to confirm connection
            for i in range(min(5, len(msg.symbol))):
                print(f"  Sample: {msg.symbol[i].symbolName}")
        
        # Save results
        with open("elite_symbols_discovery.json", "w") as f:
            json.dump(elite_hits, f)
            
        print("\n✅ Discovery Complete. Results saved to elite_symbols_discovery.json")
        reactor.stop()
        
    elif isinstance(msg, ProtoOAErrorRes):
        print(f"❌ ERROR: {msg.errorCode} - {msg.description}")
        reactor.stop()

def connected(client):
    req = ProtoOAVersionReq()
    client.send(req)

def disconnected(client, reason):
    if reactor.running:
        reactor.stop()

client.setConnectedCallback(connected)
client.setDisconnectedCallback(disconnected)
client.setMessageReceivedCallback(onMessageReceived)

print("🚀 Starting Automated Macro Symbol Discovery...")
client.startService()
reactor.run()
