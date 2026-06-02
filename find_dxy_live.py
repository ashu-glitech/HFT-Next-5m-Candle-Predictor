from ctrader_open_api import Client, Protobuf, TcpProtocol, EndPoints
from ctrader_open_api.messages.OpenApiCommonMessages_pb2 import *
from ctrader_open_api.messages.OpenApiMessages_pb2 import *
from ctrader_open_api.messages.OpenApiModelMessages_pb2 import *
from twisted.internet import reactor
import os
from dotenv import load_dotenv

load_dotenv()

CLIENT_ID = os.getenv("CTRADER_CLIENT_ID")
CLIENT_SECRET = os.getenv("CTRADER_CLIENT_SECRET")
ACCESS_TOKEN = os.getenv("CTRADER_ACCESS_TOKEN")
ACCOUNT_ID = int(os.getenv("CTRADER_ACCOUNT_ID"))

client = Client(EndPoints.PROTOBUF_LIVE_HOST, EndPoints.PROTOBUF_PORT, TcpProtocol)

def onMessageReceived(client, message):
    msg = Protobuf.extract(message)
    
    if isinstance(msg, ProtoOAVersionRes):
        req = ProtoOAApplicationAuthReq()
        req.clientId = CLIENT_ID
        req.clientSecret = CLIENT_SECRET
        client.send(req)
        
    elif isinstance(msg, ProtoOAApplicationAuthRes):
        req = ProtoOAAccountAuthReq()
        req.ctidTraderAccountId = ACCOUNT_ID
        req.accessToken = ACCESS_TOKEN
        client.send(req)
        
    elif isinstance(msg, ProtoOAAccountAuthRes):
        print(f"✅ Account {ACCOUNT_ID} Authenticated. Fetching Symbol List...")
        req = ProtoOASymbolsListReq()
        req.ctidTraderAccountId = ACCOUNT_ID
        client.send(req)
        
    elif isinstance(msg, ProtoOASymbolsListRes):
        print(f"🔍 Found {len(msg.symbol)} symbols. Searching for DXY/USDX...")
        found = False
        for s in msg.symbol:
            name = s.symbolName.upper()
            if "USDX" in name or "DXY" in name or "DOLLAR" in name:
                print(f"⭐ FOUND: {s.symbolName} (ID: {s.symbolId})")
                found = True
        
        if not found:
            print("❌ DXY/USDX not found in standard list. Checking first 20 symbols for clues...")
            for s in msg.symbol[:20]:
                print(f"  - {s.symbolName} ({s.symbolId})")
        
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

print("🚀 Starting Symbol Discovery...")
client.startService()
reactor.run()
