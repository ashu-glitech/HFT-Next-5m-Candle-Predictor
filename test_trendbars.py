from ctrader_open_api import Client, Protobuf, TcpProtocol, EndPoints
from ctrader_open_api.messages.OpenApiCommonMessages_pb2 import *
from ctrader_open_api.messages.OpenApiMessages_pb2 import *
from ctrader_open_api.messages.OpenApiModelMessages_pb2 import *
from twisted.internet import reactor
import time

CLIENT_ID = "23872_nL8DgsN2OiQQL2QwmlRI8hu0jP7K14LPsjKAYPux02Pj1Yk22m"
CLIENT_SECRET = "tzUpwCOS5F7toUO2LeSD1LbxWo95e5tplrZixCUumzGergUixW"
ACCESS_TOKEN = "u_0YxW-N8qIWTQR_IFiI3LnmFvkQET_54pLIDnoyHZo"
ACTIVE_ACCOUNT_ID = None

client = Client(EndPoints.PROTOBUF_DEMO_HOST, EndPoints.PROTOBUF_PORT, TcpProtocol)

def onMessageReceived(client, message):
    global ACTIVE_ACCOUNT_ID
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
        ACTIVE_ACCOUNT_ID = msg.ctidTraderAccount[0].ctidTraderAccountId
        req = ProtoOAAccountAuthReq()
        req.ctidTraderAccountId = ACTIVE_ACCOUNT_ID
        req.accessToken = ACCESS_TOKEN
        client.send(req)
        
    elif isinstance(msg, ProtoOAAccountAuthRes):
        # Fetch 1D Trendbars for EURUSD (id=1)
        req = ProtoOAGetTrendbarsReq()
        req.ctidTraderAccountId = ACTIVE_ACCOUNT_ID
        req.symbolId = 1
        req.period = ProtoOATrendbarPeriod.D1
        req.fromTimestamp = int((time.time() - 30 * 86400) * 1000) # 30 days
        req.toTimestamp = int(time.time() * 1000)
        client.send(req)
        print("Sent Trendbar Request for D1")
        
    elif isinstance(msg, ProtoOAGetTrendbarsRes):
        print(f"Received {len(msg.trendbar)} trendbars.")
        if len(msg.trendbar) > 0:
            b = msg.trendbar[0]
            print(f"Sample Bar: low={b.low}, deltaOpen={b.deltaOpen}, deltaHigh={b.deltaHigh}, deltaClose={b.deltaClose}, ts={b.utcTimestampInMinutes}")
        # reactor.stop()

def connected(client):
    req = ProtoOAVersionReq()
    client.send(req)

client.setConnectedCallback(connected)
client.setMessageReceivedCallback(onMessageReceived)
client.startService()
reactor.run()
