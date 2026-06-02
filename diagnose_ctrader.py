import os
import socket
import ssl
from dotenv import load_dotenv

load_dotenv()

def test_port(host, port):
    print(f"🔍 Testing connectivity to {host}:{port}...")
    try:
        sock = socket.create_connection((host, port), timeout=10)
        print(f"  ✅ TCP Connection Successful to {host}:{port}")
        
        # Try SSL Handshake
        context = ssl.create_default_context()
        ssock = context.wrap_socket(sock, server_hostname=host)
        print(f"  ✅ SSL Handshake Successful to {host}:{port}")
        ssock.close()
        return True
    except Exception as e:
        print(f"  ❌ Connection Failed: {e}")
        return False

print("--- CTRADER DIAGNOSTIC TOOL ---")
demo_host = "live.ctraderapi.com" # Shared for many
live_host = "live.ctraderapi.com" # Also shared
port = 5035

print("\n--- Testing DEMO ENDPOINT ---")
test_port("demo.ctraderapi.com", port)

print("\n--- Testing LIVE ENDPOINT ---")
test_port("live.ctraderapi.com", port)

print("\n--- Environment Check ---")
print(f"  Account ID: {os.getenv('CTRADER_ACCOUNT_ID')}")
print(f"  Access Token: {os.getenv('CTRADER_ACCESS_TOKEN')[:10]}...")
