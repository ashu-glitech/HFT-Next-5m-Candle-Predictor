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

# Standard Lite/Demo Host
client = Client(EndPoints.PROTOBUF_DEMO_HOST, EndPoints.PROTOBUF_PORT, TcpProtocol)

def onMessageReceived(client, message):
    msg = Protobuf.extract(message)
    print(f"📥 Received: {type(msg).__name__}")
    
    if isinstance(msg, ProtoOAVersionRes):
        req = ProtoOAApplicationAuthReq()
        req.clientId = CLIENT_ID
        req.clientSecret = CLIENT_SECRET
        client.send(req)
        
    elif isinstance(msg, ProtoOAApplicationAuthRes):
        print("✅ APP AUTH. Sending Account Auth...")
        req = ProtoOAAccountAuthReq()
        req.ctidTraderAccountId = ACCOUNT_ID
        req.accessToken = ACCESS_TOKEN
        client.send(req)
        
    elif isinstance(msg, ProtoOAAccountAuthRes):
        print(f"✅ ACCOUNT {ACCOUNT_ID} AUTH. Sending Symbol List Req...")
        req = ProtoOASymbolsListReq()
        req.ctidTraderAccountId = ACCOUNT_ID
        client.send(req)
        
    elif isinstance(msg, ProtoOASymbolsListRes):
        print(f"🔍 TOTAL SYMBOLS: {len(msg.symbol)}")
        symbols = []
        for s in msg.symbol:
            name = s.symbolName.upper()
            if any(x in name for x in ["DXY", "USDX", "DOLLAR"]):
                print(f"⭐ MATCH: {s.symbolName} (ID: {s.symbolId})")
        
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

print("🚀 Starting Discovery...")
client.startService()
reactor.run()
