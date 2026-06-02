#!/usr/bin/env python3
"""
🚀 FORXAI SNIPER - LIVE DASHBOARD LAUNCHER (v2)
════════════════════════════════════════════════════
One command to rule them all. Kills old processes,
starts the Backend, starts the Frontend, and opens 
the Dashboard automatically.
"""
import os
import subprocess
import time
import webbrowser
import signal
import sys

def run_command(cmd):
    try:
        subprocess.run(cmd, shell=True, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:
        pass

print("\n🧹 Initializing System Cleanup...")
run_command("kill $(lsof -t -i:8002) 2>/dev/null")
run_command("kill $(lsof -t -i:5173) 2>/dev/null")
run_command("pkill -f ctrader_unified_server.py")
run_command("pkill -f 'npm run dev'")
time.sleep(2) 

print("🚀 Launching FORXAI Unified Ecosystem...")

# Path to the frontend directory
client_dir = os.path.join(os.getcwd(), "client")

# Start Frontend in background
try:
    print("📈 Starting React Dashboard (Vite)...")
    frontend_process = subprocess.Popen(
        ["npm", "run", "dev"], 
        cwd=client_dir,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )
    
    # Start Backend in main process to see logs
    print("🧠 Starting Neural Backend & cTrader Sync...")
    print("🔗 Opening Dashboard: http://localhost:5173")
    
    # Wait a sec for vite to warm up before opening browser
    time.sleep(3)
    webbrowser.open("http://localhost:5173")
    
    # Run the server
    subprocess.run(["python3", "ctrader_unified_server.py"])
    
except KeyboardInterrupt:
    print("\n🛑 Shutting down safely...")
    frontend_process.terminate()
    run_command("kill $(lsof -t -i:8002) 2>/dev/null")
    run_command("kill $(lsof -t -i:5173) 2>/dev/null")
    sys.exit(0)
