import socket

host = "demo.p.ctrader.com"
port = 5035

print(f"Testing connection to {host} on port {port}...")

try:
    s = socket.create_connection((host, port), timeout=5)
    print("✅ SUCCESS: Port 5035 is OPEN and cTrader is reachable!")
    s.close()
except socket.timeout:
    print("❌ ERROR: Connection TIMED OUT. Your ISP or Firewall is blocking port 5035.")
except Exception as e:
    print(f"❌ ERROR: Connection FAILED: {e}")
