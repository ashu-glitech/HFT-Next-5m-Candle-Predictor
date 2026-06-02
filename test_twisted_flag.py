from ctrader_open_api import Client, TcpProtocol, EndPoints
from twisted.internet import reactor
import sys

def connected(client):
    print("SUCCESS: Connected!")
    reactor.stop()

def error(failure):
    print("ERROR:", failure)
    reactor.stop()

client = Client(EndPoints.PROTOBUF_DEMO_HOST, EndPoints.PROTOBUF_PORT, TcpProtocol)
client.setConnectedCallback(connected)
client.setDisconnectedCallback(lambda c, r: print("Disconnected", r))

print("Starting service...")
d = client.startService()
d.addErrback(error)

print("Starting reactor with installSignalHandlers=" + sys.argv[1])
reactor.run(installSignalHandlers=(sys.argv[1] == "True"))
