#!/bin/bash
# ╔══════════════════════════════════════════════════════════╗
# ║  🚀 RUN ALL — Divine Oracle V3.9.2                      ║
# ║  Starts all 3 processes in separate terminal tabs.       ║
# ║  Usage:  bash run_all.sh                                 ║
# ║  Stop:   bash run_all.sh stop                            ║
# ╚══════════════════════════════════════════════════════════╝

DIR="/Users/admin/Downloads/forx"
CLIENT_DIR="$DIR/client"

stop_all() {
    echo "🛑 Stopping all processes..."
    pkill -f "predictor.py"      && echo "  ✅ predictor stopped"
    pkill -f "ctrader_unified"   && echo "  ✅ main server stopped"
    pkill -f "vite"              && echo "  ✅ frontend stopped"
    echo "✅ All stopped."
    exit 0
}

if [ "$1" = "stop" ]; then
    stop_all
fi

echo ""
echo "╔══════════════════════════════════════════════════════════╗"
echo "║  🚀 Divine Oracle V3.9.2 — FULL STACK LAUNCH            ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""

# Kill anything already running
pkill -f "predictor.py"    2>/dev/null
pkill -f "ctrader_unified" 2>/dev/null
pkill -f "vite"            2>/dev/null
sleep 2

# Start predictor in background (reads JSON → runs model → writes predictions.json)
echo "  🧠 Starting Predictor (.pth model → predictions.json)..."
cd "$DIR" && python3 -u predictor.py > logs/predictor.log 2>&1 &
PR_PID=$!
echo "     PID: $PR_PID"

sleep 2

# Start main unified server (reads predictions.json → WebSocket → Dashboard)
echo "  🔌 Starting Main Server (WebSocket + REST API)..."
cd "$DIR" && python3 -u ctrader_unified_server.py > logs/server.log 2>&1 &

SV_PID=$!
echo "     PID: $SV_PID"

sleep 3

# Start frontend dashboard
echo "  🖥️  Starting Dashboard UI (localhost:5173)..."
cd "$CLIENT_DIR" && npm run dev > "$DIR/logs/frontend.log" 2>&1 &
FE_PID=$!
echo "     PID: $FE_PID"

echo ""
echo "╔══════════════════════════════════════════════════════════╗"
echo "║  ✅ ALL SYSTEMS RUNNING                                  ║"
echo "║  Dashboard  → http://localhost:5173                      ║"
echo "║  API        → http://localhost:8002                      ║"
echo "║  WebSocket  → ws://localhost:8002/ws                     ║"
echo "║                                                          ║"
echo "║  Live Logs:                                              ║"
echo "║    tail -f logs/predictor.log                            ║"
echo "║    tail -f logs/server.log                               ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""
echo "  To STOP everything: bash run_all.sh stop"
echo ""
