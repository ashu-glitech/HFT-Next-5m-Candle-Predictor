"""
🚀 UNIFIED CTRADER LIVE SERVER
═══════════════════════════════════════════════════════════
"""

import sys
import os
import asyncio
import json
import math
import csv
import threading
import time
import signal
from datetime import datetime, timedelta, timezone
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from numba import njit
import requests
import re
from bs4 import BeautifulSoup

import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
import traceback
from fastapi.responses import JSONResponse
from dotenv import load_dotenv

# Load Environment
load_dotenv()

# ══════════════════════════════════════════════════════════
# 📡 CTRADER API IMPORTS
# ══════════════════════════════════════════════════════════

CTRADER_AVAILABLE = False
try:
    from ctrader_open_api import Client, Protobuf, TcpProtocol, EndPoints
    from ctrader_open_api.messages.OpenApiCommonMessages_pb2 import *
    from ctrader_open_api.messages.OpenApiMessages_pb2 import *
    from ctrader_open_api.messages.OpenApiModelMessages_pb2 import *
    from twisted.internet import reactor as twisted_reactor, task, defer
    CTRADER_AVAILABLE = True
except ImportError as e:
    print(f"⚠️  cTrader API not available: {e}")

# ══════════════════════════════════════════════════════════
# ⚙️ CONFIGURATION
# ══════════════════════════════════════════════════════════

CLIENT_ID = os.getenv("CTRADER_CLIENT_ID")
CLIENT_SECRET = os.getenv("CTRADER_CLIENT_SECRET")
ACCESS_TOKEN = os.getenv("CTRADER_ACCESS_TOKEN")
ACCOUNT_ID = int(os.getenv("CTRADER_ACCOUNT_ID", "46809331"))

# Dynamic Symbol Map (Populated at runtime)
SYMBOLS = {} 
SYMBOL_NAME_TO_ID = {} 
TARGET_SYMBOLS = ["EURUSD", "GBPUSD", "DXY"]

WINDOW_SIZE = 1500 # 🔱 Expanded buffer for 5m TF Accuracy
IST = timezone(timedelta(hours=5, minutes=30))
SERVER_PORT = 8002
WHALE_WALL_THRESHOLD = 500000 

# 🛡️ SHARED STATE LOCK
state_lock = threading.Lock()

# ══════════════════════════════════════════════════════════
# 📦 SHARED STATE
# ══════════════════════════════════════════════════════════

candle_store = defaultdict(lambda: defaultdict(list))
live_candles = defaultdict(dict)
last_price = {}
last_tick_time = {}
last_resubscribe_time = {}

# Price history for neural prediction per symbol
price_histories = defaultdict(lambda: deque(maxlen=WINDOW_SIZE + 1))
tick_history = defaultdict(lambda: deque(maxlen=WINDOW_SIZE)) # 🔱 V3.9.1 High-Density Physics Buffer

# Live L2 metrics cache for real-time dashboard (Multi-TF v7.0)
live_l2_cache = defaultdict(lambda: {
    "imbalance": 0.0, 
    "total_v": 0, 
    "wall": {
        "1min": {"type": "NONE", "size": "NONE", "intensity": 0, "last_ts": 0, "verdict_ts": 0, "locked_ts": 0, "action": "NONE"},
        "3min": {"type": "NONE", "size": "NONE", "intensity": 0, "last_ts": 0, "verdict_ts": 0, "locked_ts": 0, "action": "NONE"},
        "5min": {"type": "NONE", "size": "NONE", "intensity": 0, "last_ts": 0, "verdict_ts": 0, "locked_ts": 0, "action": "NONE"},
        "victory_data": {
            "PUMP": {"1min": "SCANNING", "3min": "SCANNING", "5min": "SCANNING", "1min_val": 0, "3min_val": 0, "5min_val": 0},
            "DUMP": {"1min": "SCANNING", "3min": "SCANNING", "5min": "SCANNING", "1min_val": 0, "3min_val": 0, "5min_val": 0},
            "speed": 0, "speed_label": "🐢 STEADY", "strength_label": "⚠️ WEAKENING"
        },
        "persistent": {"1min": "PENDING", "3min": "PENDING", "5min": "PENDING"}
    }
})
l2_flow_sequence = defaultdict(lambda: deque(maxlen=200)) # Tracks last 200 DOM updates
tick_velocity_tracker = defaultdict(lambda: deque(maxlen=200)) # Tracks tick timestamps for volume proxy
active_fvg = defaultdict(lambda: {"type": "NONE", "gap": []}) # symbol -> latest active FVG gap [low, high]
daily_high = defaultdict(float) # Tracks daily high per symbol
daily_low = defaultdict(lambda: 999.0) # Tracks daily low per symbol
smt_status = {"EURUSD": "NONE"} # Bullish if EUR LL + GBP HL; Bearish if EUR HH + GBP LH
cvd_state = defaultdict(float) # Tracks cumulative volume delta
spoof_alerts = defaultdict(bool) # Tracks active spoofing detections

# 📊 THE VAULT: LOCAL VOLUME PROFILE (POC) STATE
daily_poc = defaultdict(float)
poc_volumes = defaultdict(lambda: defaultdict(float))
last_inference_time = defaultdict(float) # 🔱 Throttle for High-Density Inference
# 🔱 Candle-Locked Prediction Timestamps (per TF)
# Predictions update once per candle, NOT every tick
last_prediction_candle = {"1min": 0, "3min": 0, "5min": 0}

volume_profile = defaultdict(lambda: defaultdict(int)) # symbol -> price_bucket(1-pip) -> tick_count
daily_high = defaultdict(lambda: 0.0) # symbol -> current daily high
daily_low = defaultdict(lambda: 9999.0) # symbol -> current daily low
liquidity_sweeps = defaultdict(lambda: {"type": "NONE", "timestamp": 0}) # symbol -> latest sweep info
level_sweeps = defaultdict(lambda: {"daily_high": False, "daily_low": False, "asian_high": False, "asian_low": False}) # V4.2 Trap Tracking
tick_energy_tracker = defaultdict(lambda: deque(maxlen=300)) # Tracks tick timestamps for energy calculation
price_window = defaultdict(lambda: deque(maxlen=300)) # Tracks recent prices for volatility checks

# 🛡️ INSTITUTIONAL FILTERS: SSI & SESSION RANGES
ssi_sentiment = {"EURUSD": 50.0} # Percent LONG (e.g. 75 means 75% retail long)
asian_range = {"high": 0.0, "low": 9999.0} # Asian session high/low
prev_day_range = {"high": 0.0, "low": 9999.0} # Previous day high/low
killzone_active = False # Tracks if London/NY is active
dxy_trend = "NEUTRAL"
dxy_last_price = 100.0
dxy_history = deque(maxlen=20)

# 🔴 Market Status Tracker
last_market_tick_time = time.time()

# AI Models (PyTorch) - MOVED TO PREDICTOR
model_v391 = None

# ══════════════════════════════════════════════════════════
# 📥 TICK HYDRATION (RADIO CACHE)
# ══════════════════════════════════════════════════════════

TICK_CACHE_FILE = "tick_history_v391.json"

def save_tick_history():
    """Saves the high-density physics buffer to disk."""
    try:
        data = {sym: list(ticks) for sym, ticks in tick_history.items()}
        with open(TICK_CACHE_FILE, "w") as f:
            json.dump(data, f)
    except Exception as e:
        print(f"  ⚠️ Tick Save Error: {e}")

def hydrate_tick_history():
    """Loads previous ticks from disk to prevent 0% warm-up stall."""
    global tick_history
    if os.path.exists(TICK_CACHE_FILE):
        try:
            with open(TICK_CACHE_FILE, "r") as f:
                data = json.load(f)
                for sym, ticks in data.items():
                    tick_history[sym] = deque(ticks, maxlen=WINDOW_SIZE)
                    # 🔱 WARM UP PHYSICS ENGINES
                    now = time.time()
                    for i, t in enumerate(ticks):
                        # Spoof timestamps for history (100ms apart) to warm up velocity
                        ts = now - ((len(ticks) - i) * 0.1)
                        tick_energy_tracker[sym].append(ts)
                        price_window[sym].append(t[0]) # Use Bid price
            print(f"  📥 Hydrated {sum(len(v) for v in tick_history.values())} ticks. Physics Engines WARMED.")
        except Exception as e:
            print(f"  ⚠️ Tick Hydration Error: {e}")

# 📊 VWAP STATE
vwap_data = defaultdict(lambda: {"cum_vol": 0, "cum_pv": 0.0, "vwap": 0.0}) # symbol -> vwap stats

# latest neural pulse
neural_pulse = {
    "direction": "NEUTRAL",
    "probability": 50.0,
    "predicted_pips": 0.0,
    "pips": 0.0,
    "timestamp": "--:--:--",
    "price": 0.0,
    "ai_narrative": "AI Sensei is observing the tape...",
    "ai_bias": 0.0,
}

# Per-timeframe neural pulses for multi-TF predictions
neural_pulses = {
    "1min": {"direction": "NEUTRAL", "probability": 0.0, "predicted_pips": 0.0, "pips": 0.0, "timestamp": "--:--:--", "price": 0.0},
    "3min": {"direction": "NEUTRAL", "probability": 0.0, "predicted_pips": 0.0, "pips": 0.0, "timestamp": "--:--:--", "price": 0.0},
    "5min": {"direction": "NEUTRAL", "probability": 0.0, "predicted_pips": 0.0, "pips": 0.0, "timestamp": "--:--:--", "price": 0.0},
}

# Active account ID
active_account_id = None

# Snapshot Engine State
order_books = defaultdict(lambda: {"bids": {}, "asks": {}})
snapshot_buffer = defaultdict(list)
last_snapshot_time = defaultdict(int)
active_account_id = None

# Whale Tracker State
wall_tracker = defaultdict(lambda: {"bids": {}, "asks": {}})
spoof_alert_counter = defaultdict(int)

# Connected WebSocket clients
ws_clients = set()

# 🏆 PERFORMANCE TRACKER STATE
pending_validations = {} # target_time -> {direction, entry_price, probability, etc.}
accuracy_stats = {
    "total": 0,
    "wins": 0,
    "losses": 0,
    "win_rate": 0.0,
    "total_pips": 0.0
}

# Persistent Stats Loader
STATS_FILE = "sniper_stats.json"
# 🌐 INSTITUTIONAL DATA WORKERS
# ══════════════════════════════════════════════════════════

myfxbook_session = None

def login_to_myfxbook():
    """Authenticates with Myfxbook API to get a session ID."""
    global myfxbook_session
    email = os.getenv("MYFXBOOK_EMAIL")
    password = os.getenv("MYFXBOOK_PASSWORD")
    if not email or not password:
        print("  ⚠️ Myfxbook Credentials Missing in .env")
        return False
    
    try:
        url = f"https://www.myfxbook.com/api/login.json?email={email}&password={password}"
        r = requests.get(url, timeout=15)
        data = r.json()
        if data.get("error") == "false" or not data.get("error"):
            myfxbook_session = data.get("session")
            print(f"  ✅ Myfxbook Login Successful. Session: {myfxbook_session[:8]}...")
            return True
        else:
            print(f"  ❌ Myfxbook Login Failed: {data.get('message')}")
            return False
    except Exception as e:
        print(f"  ⚠️ Myfxbook Login Error: {e}")
        return False

def fetch_sentiment():
    """Fetches real-time retail sentiment from Myfxbook Community Outlook API."""
    global ssi_sentiment, myfxbook_session
    while True:
        try:
            if not myfxbook_session:
                if not login_to_myfxbook():
                    time.sleep(300)
                    continue
            
            url = f"https://www.myfxbook.com/api/get-community-outlook.json?session={myfxbook_session}"
            r = requests.get(url, timeout=15)
            data = r.json()
            
            if data.get("error") == "true":
                print(f"  ⚠️ Myfxbook API Error: {data.get('message')}. Retrying Login...")
                myfxbook_session = None
                continue
            
            symbols_data = data.get("symbols", [])
            found_eur = False
            for item in symbols_data:
                name = item.get("name", "")
                if name == "EURUSD":
                    ssi_sentiment["EURUSD"] = float(item.get("longPercentage", 50.0))
                    found_eur = True
                elif name == "GBPUSD":
                    ssi_sentiment["GBPUSD"] = float(item.get("longPercentage", 50.0))
            
            if found_eur:
                print(f"  👥 [SSI UPDATE] Myfxbook EURUSD: {ssi_sentiment['EURUSD']}% Long")
            else:
                print("  ⚠️ Myfxbook API: EURUSD sentiment not found in response.")
                
        except Exception as e:
            print(f"  ⚠️ Myfxbook Fetch Error: {e}")
            myfxbook_session = None # Reset session on error to force re-login
        
        # Free API limit is 100/day. 24*60/15 = 96 requests. 15 mins is safe.
        time.sleep(900) 

def update_session_levels():
    """Tracks Asian Session (12am-8am UTC) and PDH/PDL."""
    global asian_range, prev_day_range, killzone_active
    while True:
        try:
            now = datetime.now(timezone.utc)
            # IST context (Asian session is roughly 12am-8:30am IST)
            ist_now = datetime.now(IST)
            hour = ist_now.hour
            
            # Killzone Logic (IST)
            # London Open Killzone: 12:30 PM - 3:30 PM IST
            # NY Open Killzone: 6:30 PM - 9:30 PM IST
            is_london = (hour >= 12 and ist_now.minute >= 30) or (hour in [13, 14, 15])
            is_ny = (hour >= 18 and ist_now.minute >= 30) or (hour in [19, 20, 21])
            killzone_active = is_london or is_ny

            # Asian Range Tracker (00:00 - 08:30 IST)
            if hour < 9:
                symbol = "EURUSD"
                price = last_price.get(symbol, 0.0)
                if price > 0:
                    if price > asian_range["high"]: asian_range["high"] = price
                    if price < asian_range["low"]: asian_range["low"] = price
            
            # Reset daily ranges at Midnight IST
            if hour == 0 and ist_now.minute == 0:
                prev_day_range["high"] = daily_high["EURUSD"]
                prev_day_range["low"] = daily_low["EURUSD"]
                daily_high["EURUSD"] = 0
                daily_low["EURUSD"] = 9999
                asian_range = {"high": 0.0, "low": 9999.0}

        except Exception as e:
            print(f"  ⚠️ Session Engine Error: {e}")
        
        time.sleep(60)

# Start workers
# threading.Thread(target=fetch_sentiment, daemon=True).start()

threading.Thread(target=update_session_levels, daemon=True).start()

def load_stats():
    global accuracy_stats
    if os.path.exists(STATS_FILE):
        try:
            with open(STATS_FILE, "r") as f:
                accuracy_stats.update(json.load(f))
        except: pass

load_stats()

def save_stats():
    try:
        with open(STATS_FILE, "w") as f:
            json.dump(accuracy_stats, f)
    except: pass

# cTrader connection status
ctrader_connected = False

# Timezone setup (Indian Standard Time UTC+5:30)
IST = timezone(timedelta(hours=5, minutes=30))

def get_ist_time(ts_ms=None):
    if ts_ms:
        return datetime.fromtimestamp(ts_ms / 1000, tz=IST).strftime("%H:%M:%S")
    return datetime.now(IST).strftime("%H:%M:%S")

# Per-symbol: which candle_open_time we last predicted for (to fire ONCE per candle)
last_predicted_candle = defaultdict(int)
last_predicted_candle_tf = defaultdict(lambda: defaultdict(int))

# Broker Sync: offset = broker_ts - local_ts
broker_time_offset = 0

def get_synced_time():
    """Returns local system time (World Time) to match TradingView boundaries."""
    return int(time.time() * 1000)

def safe_extract_json(text, key="bias"):
    """Robustly extracts a value from AI response even if it's wrapped in backticks/text."""
    try:
        # Try finding json block
        if "```json" in text:
            text = text.split("```json")[1].split("```")[0]
        elif "```" in text:
            text = text.split("```")[1].split("```")[0]
        
        data = json.loads(text.strip())
        return float(data.get(key, 0.0))
    except:
        # Fallback to regex if json.loads fails
        import re
        match = re.search(rf'"{key}"\s*:\s*(-?\d*\.?\d+)', text)
        if match: return float(match.group(1))
        return 0.0

def load_sniper_history():
    """Loads saved signals from JSON so they appear in the AI History tab instantly."""
    history_file = "sniper_history.json"
    if os.path.exists(history_file):
        try:
            with open(history_file, "r") as f:
                data = json.load(f)
                # Ensure all historical entries have timestamp_ms for React keys
                for h in data:
                    if "timestamp_ms" not in h:
                        try: h["timestamp_ms"] = int(datetime.fromisoformat(h["timestamp"]).timestamp() * 1000)
                        except: h["timestamp_ms"] = int(time.time() * 1000)
                print(f"  📂 Loaded {len(data)} saved signals from {history_file}")
                return data
        except Exception as e:
            print(f"  ⚠️ Error loading history: {e}")
    return []

# Pre-load history
saved_history = load_sniper_history()

# --- Candle Pattern Detection (from Nifty Elite Script) ---
def get_candle_name(candles):
    if not candles or len(candles) < 2: return "None"
    # c=current, p=previous, p2=two back
    c = candles[-1]; p = candles[-2]; p2 = candles[-3] if len(candles) >= 3 else p
    
    # Math helpers
    body = lambda x: abs(float(x.get('close',0)) - float(x.get('open',0)))
    rng = lambda x: float(x.get('high',0)) - float(x.get('low',0)) if float(x.get('high',0)) != float(x.get('low',0)) else 0.00001
    is_green = lambda x: float(x.get('close',0)) > float(x.get('open',0))
    is_red = lambda x: float(x.get('close',0)) < float(x.get('open',0))
    is_doji = lambda x: body(x) < rng(x) * 0.1
    lw = lambda x: min(float(x.get('open',0)), float(x.get('close',0))) - float(x.get('low',0))
    uw = lambda x: float(x.get('high',0)) - max(float(x.get('open',0)), float(x.get('close',0)))
    mid = lambda x: (float(x.get('open',0)) + float(x.get('close',0))) / 2.0
    
    # 1. Doji
    if is_doji(c): return "Dragonfly Doji" if lw(c) > rng(c)*0.7 else "Gravestone Doji" if uw(c) > rng(c)*0.7 else "Doji"
    # 2. Bullish/Bearish Power (Marubozu)
    if body(c) > rng(c)*0.9: return "Bullish Marubozu" if is_green(c) else "Bearish Marubozu"
    # 3. Hammer / Hanging Man (Sniper Reversals)
    if lw(c) >= 2*body(c) and body(c)>0 and uw(c)<body(c): return "Hammer" if is_green(c) else "Hanging Man"
    if uw(c) >= 2*body(c) and body(c)>0 and lw(c)<body(c): return "Shooting Star" if is_red(c) else "Inverted Hammer"
    # 4. Two-Candle: Engulfing (Momentum)
    if is_red(p) and is_green(c) and float(c['close'])>float(p['open']) and float(c['open'])<float(p['close']): return "Bullish Engulfing"
    if is_green(p) and is_red(c) and float(c['close'])<float(p['open']) and float(c['open'])>float(p['close']): return "Bearish Engulfing"
    
    return "Bullish Candle" if is_green(c) else "Bearish Candle" if is_red(c) else "Neutral"

# Timeframe config
TIMEFRAME_CONFIG = {
    1: ("1min", None), 
    3: ("3min", None),
    5: ("5min", None),
    15: ("15min", None),
    60: ("1hour", None)
}

# ══════════════════════════════════════════════════════════
# 🧠 LOAD NEURAL MODELS
# ══════════════════════════════════════════════════════════

model_v391 = None  # 🔱 Digital Twin Brain

def load_models():
    # Deprecated: AI models are now loaded in the standalone predictor.py
    pass



# ══════════════════════════════════════════════════════════
# 🕯️ CANDLE LOGIC
# ══════════════════════════════════════════════════════════

def get_candle_open_time(timestamp_ms, tf_minutes):
    tf_ms = tf_minutes * 60 * 1000
    return (timestamp_ms // tf_ms) * tf_ms

def calculate_order_book_metrics(symbol):
    """
    Analyzes the L2 Order Book (DOM) for Imbalance and Major Walls.
    Returns: {imbalance: float, total_v: int, top_bid: int, top_ask: int}
    """
    book = order_books.get(symbol)
    if not book or not book.get("bids") or not book.get("asks"):
        return {"imbalance": 0.0, "total_v": 0, "top_bid": 0, "top_ask": 0}
    
    # Get top 10 levels for analysis
    sorted_bids = sorted(book["bids"].items(), key=lambda x: x[0], reverse=True)[:10]
    sorted_asks = sorted(book["asks"].items(), key=lambda x: x[0])[:10]
    
    total_bid_vol = sum(v for _, v in sorted_bids)
    total_ask_vol = sum(v for _, v in sorted_asks)
    total_v = total_bid_vol + total_ask_vol
    
    if total_v == 0:
        return {"imbalance": 0.0, "total_v": 0, "top_bid": 0, "top_ask": 0}
    
    imbalance = (total_bid_vol - total_ask_vol) / total_v  # -1 to +1
    top_bid = sorted_bids[0][1] if sorted_bids else 0
    top_ask = sorted_asks[0][1] if sorted_asks else 0
    
    return {"imbalance": imbalance, "total_v": total_v, "top_bid": top_bid, "top_ask": top_ask}

# ── 🧱 57-ALPHA WALL PHYSICS ENGINE (UNIFIED v6.6) ──────────────────


def update_wall_status_logic(symbol, ts_ms, cur_sec, elapsed_3m, elapsed_5m):
    """
    Stand-alone physics engine that can be triggered by ticks OR heartbeat.
    Decoupling this ensures 3m/5m verdicts are NEVER missed due to low volume.
    """
    try:
        with state_lock:
            # 🧪 1. L2 DOM METRICS
            l2_metrics = calculate_order_book_metrics(symbol)
            dom_imbalance = l2_metrics.get("imbalance", 0.0)
            
            history = list(tick_history[symbol])
            if len(history) < 20: return

            # Initialize Cache
            if "wall" not in live_l2_cache[symbol]:
                live_l2_cache[symbol]["wall"] = {
                    "1min": {"size": "SCANNING", "intensity": 0, "last_ts": 0, "verdict_ts": 0, "action": "NONE"},
                    "3min": {"size": "SCANNING", "intensity": 0, "last_ts": 0, "verdict_ts": 0, "action": "NONE"},
                    "5min": {"size": "SCANNING", "intensity": 0, "last_ts": 0, "verdict_ts": 0, "action": "NONE"},
                    "victory_data": {
                        "PUMP": {"1min": "SCANNING", "3min": "SCANNING", "5min": "SCANNING", "1min_val": 0, "3min_val": 0, "5min_val": 0},
                        "DUMP": {"1min": "SCANNING", "3min": "SCANNING", "5min": "SCANNING", "1min_val": 0, "3min_val": 0, "5min_val": 0},
                        "speed": 0, "speed_label": "🐢 STEADY"
                    },
                    "persistent": {"1min": "PENDING", "3min": "PENDING", "5min": "PENDING"}
                }
            
            v_cache = live_l2_cache[symbol]["wall"]["victory_data"]
            
            # Physics Measures
            now_ms = ts_ms
            def get_metrics(num_ticks):
                win = history[-num_ticks:]
                if not win: return 0, 0, 0
                p_s, p_e = win[0][0], win[-1][0]
                delta = (p_e - p_s) * 100000
                p_h, p_l = max(t[0] for t in win), min(t[0] for t in win)
                rng = (p_h - p_l) * 100000
                comp = (len(win)/(rng+0.5))*10
                return delta, comp, len(win)

            for tf in ["1min", "3min", "5min"]:
                try:
                    tf_m = 1 if tf == "1min" else 3 if tf == "3min" else 5
                    elapsed = cur_sec if tf == "1min" else (elapsed_3m if tf == "3min" else elapsed_5m)
                    pct = (elapsed / (tf_m * 60.0)) * 100.0
                    
                    is_preliminary = pct >= 80.0
                    is_final_lock = pct >= 98.0
                    signal_phase = "FINAL LOCK" if is_final_lock else ("PRELIMINARY" if is_preliminary else "BUILDING")
                    
                    # 🔱 DYNAMIC WINDOW SELECTION
                    n_win = 60 if tf=="1min" else 180 if tf=="3min" else 300
                    delta, comp, n = get_metrics(n_win)
                    
                    # 🔱 V28 QUANTUM TICK PHYSICS (Velocity & Entropy)
                    up_e = sum(max(0, (history[i][0]-history[i-1][0])*100000) for i in range(len(history)-n+1, len(history)))
                    dn_e = sum(abs(min(0, (history[i][0]-history[i-1][0])*100000)) for i in range(len(history)-n+1, len(history)))
                    total_e = up_e + dn_e + 1e-6
                    
                    buy_effort = up_e / total_e
                    sell_effort = dn_e / total_e
                    
                    start_price = history[len(history)-n][0]
                    end_price = history[-1][0]
                    delta_pips = (end_price - start_price) * 100000.0
                    
                    # 1. Acceleration / Jerk (Velocity of ticks)
                    mid_idx = len(history) - (n // 2)
                    v_first_half = abs(history[mid_idx][0] - start_price) * 100000.0
                    v_second_half = abs(end_price - history[mid_idx][0]) * 100000.0
                    is_accelerating = v_second_half > (v_first_half * 1.5)
                    
                    # 2. Shannon Entropy (Chaos vs Algorithmic Execution)
                    dir_changes = sum(1 for i in range(len(history)-n+2, len(history)) 
                                      if (history[i][0] > history[i-1][0] and history[i-1][0] < history[i-2][0]) or 
                                         (history[i][0] < history[i-1][0] and history[i-1][0] > history[i-2][0]))
                    entropy = dir_changes / max(1, n)
                    is_algorithmic = entropy < 0.25  # Low chop means institutions are driving it linearly
                    
                    # Detect True Absorption
                    is_bullish_absorption = (sell_effort > 0.65) and (delta_pips >= -1.5)
                    is_bearish_absorption = (buy_effort > 0.65) and (delta_pips <= 1.5)
                    is_absorption = is_bullish_absorption or is_bearish_absorption
                    
                    # Core Prediction Verdict
                    if is_bullish_absorption:
                        price_dir = 1
                        conviction = sell_effort + (0.1 if is_accelerating else 0)
                    elif is_bearish_absorption:
                        price_dir = -1
                        conviction = buy_effort + (0.1 if is_accelerating else 0)
                    else:
                        price_dir = 1 if delta_pips > 0 else -1
                        conviction = (abs(up_e - dn_e) / total_e) + (0.1 if is_algorithmic else 0)
                        
                    is_impulse = conviction > 0.45
                    is_breaking = (comp > 80 and is_impulse) or is_absorption
                    
                    # Expected Range
                    pips_per_min = (total_e / max(1.0, (n / 60.0))) 
                    expected_range = pips_per_min * tf_m * (1.0 + (comp / 100.0))
                    
                    if is_breaking or is_accelerating:
                        expected_range *= 1.8
                    
                    predicted_pips = round(max(3.5, min(expected_range, 150.0)), 1)
                    
                    # Dynamic Body Size
                    raw_body = conviction * 100.0
                    if is_breaking and is_algorithmic:
                        body_pct = 95
                    elif is_impulse:
                        body_pct = max(55, min(90, int(raw_body * 1.5)))
                    else:
                        body_pct = max(8, min(45, int(raw_body)))
                        
                    # Dynamic Wicks
                    rem = max(0, 100 - body_pct)
                    top_w = 2 if (price_dir > 0 and is_impulse) else rem // 2
                    bot_w = 2 if (price_dir < 0 and is_impulse) else rem // 2
                    
                    # Pro-Pattern Extraction
                    if is_bullish_absorption:
                        final_label = "🧊 BUY WALL (ABSORPTION)"
                    elif is_bearish_absorption:
                        final_label = "🧊 SELL WALL (ABSORPTION)"
                    elif is_breaking and is_accelerating:
                        final_label = "🌌 QUANTUM EXPLOSION"
                    elif is_breaking:
                        final_label = "🚀 MEGA BREAKOUT"
                    elif is_impulse:
                        if is_algorithmic:
                            final_label = "🤖 ALGO TREND (MARUBOZU)"
                        elif body_pct >= 85:
                            final_label = "⚔️ MARUBOZU (STRONG)"
                        else:
                            final_label = "🔥 TREND CONTINUATION"
                    elif conviction > 0.25:
                        final_label = "📈 CHOPPY UP" if price_dir > 0 else "📉 CHOPPY DOWN"
                    elif body_pct <= 12:
                        final_label = "⚖️ DOJI (HIGH ENTROPY)"
                    else:
                        final_label = "⚖️ SPINNING TOP"
                        
                    if is_preliminary or is_final_lock:
                        final_label = f"🎯 {final_label} | {predicted_pips} PIPS"

                    visual = {
                        "body": int(body_pct),
                        "top": int(top_w), "bot": int(bot_w), "color": "green" if price_dir > 0 else "red",
                        "pip_target": float(predicted_pips),
                        "signal_price": float(round(history[-1][0] + (price_dir*predicted_pips/100000), 5)),
                        "signal_phase": str(signal_phase),
                        "prediction_label": str(final_label),
                        "is_breaking": bool(is_breaking)
                    }
                    
                    v_cache[f"{tf}_visual"] = visual
                    v_cache[f"{tf}_target_candle"] = str(final_label)
                    v_cache[f"{tf}_signal_phase"] = str(signal_phase)
                    
                    status = "🏆 LOCKED" if is_final_lock else ("🟡 PRELIM" if is_preliminary else "BUILDING")
                    v_cache["PUMP"][tf] = status if price_dir > 0 else "SCANNING"
                    v_cache["DUMP"][tf] = status if price_dir < 0 else "SCANNING"
                    v_cache["PUMP"][f"{tf}_val"] = float(round((up_e/total_e)*100, 0))
                    v_cache["DUMP"][f"{tf}_val"] = float(round((dn_e/total_e)*100, 0))
                    
                    live_l2_cache[symbol]["wall"][tf]["size"] = status if is_final_lock else "SCANNING"
                except Exception as e: pass
    except Exception as e: print(f"  ⚠️ Physics Error: {e}")

def calculate_order_book_metrics(symbol):
    """
    Analyzes the L2 Order Book (DOM) for Imbalance and Major Walls.
    Returns: {imbalance: float, near_bids: int, near_asks: int, top_bid: int, top_ask: int}
    """
    book = order_books.get(symbol)
    if not book or not book["bids"] or not book["asks"]:
        return {"imbalance": 0.0, "total_v": 0, "top_bid": 0, "top_ask": 0}
        
    # Get top 10 levels
    sorted_bids = sorted(book["bids"].items(), key=lambda x: x[0], reverse=True)[:10]
    sorted_asks = sorted(book["asks"].items(), key=lambda x: x[0])[:10]
    
    total_bid_v = sum(v for p, v in sorted_bids)
    total_ask_v = sum(v for p, v in sorted_asks)
    total_v = total_bid_v + total_ask_v
    
    imbalance = (total_bid_v - total_ask_v) / (total_v + 1e-8)
    
    return {
        "imbalance": round(imbalance, 3),
        "total_v": total_v,
        "top_bid": sorted_bids[0][1] if sorted_bids else 0,
        "top_ask": sorted_asks[0][1] if sorted_asks else 0,
        "bid_wall": max(v for p, v in sorted_bids) if sorted_bids else 0,
        "ask_wall": max(v for p, v in sorted_asks) if sorted_asks else 0
    }

def calculate_macro_compass(symbol):
    """Layer 1: Directional Bias (updated 15-30m). Returns (bias_direction, score)."""
    score = 0.0
    bias = "NEUTRAL"
    
    # 1. DXY Alignment (30%)
    if dxy_trend == "BEARISH": # DXY down = EURUSD UP
        score += 30
    elif dxy_trend == "BULLISH": # DXY up = EURUSD DOWN
        score -= 30
        
    # 2. SSI Retail Sentiment (30%) - CONTRARIAN
    # If retail is >60% Long, institutions want to Short (Bias Down)
    retail_long = ssi_sentiment.get(symbol, 50.0)
    if retail_long > 60:
        score -= 30
    elif retail_long < 40:
        score += 30
        
    # 3. SMT Divergence (20%)
    smt = smt_status.get(symbol, "NONE")
    if smt == "BULLISH": score += 20
    elif smt == "BEARISH": score -= 20
    
    # 4. Liquidity Brackets (20%) - PDH/PDL/Asian
    price = last_price.get(symbol, 0.0)
    if price > 0:
        # Check against Asian Range & PD Range (Sweep Rejection)
        if price > asian_range["high"] or (prev_day_range["high"] > 0 and price > prev_day_range["high"]):
            score -= 20 # Over-extended top
        if price < asian_range["low"] or (prev_day_range["low"] < 9999 and price < prev_day_range["low"]):
            score += 20 # Over-extended bottom
            
    if score >= 40: bias = "UP"
    elif score <= -40: bias = "DOWN"
    
    return bias, min(abs(score), 100.0)

def calculate_micro_trigger(symbol, tf, direction, l2_bias, price, ote_label="NONE", cvd_div="NONE", poc_status="NONE"):
    """Layer 2: Technical Confluence (Confirmation for AI). Returns 0-100 score."""
    score = 0.0
    
    # Neural AI is now handled separately in fuser (90% weight)
    # The following indicators provide the remaining 10% confirmation.

    
    # 2. SSL Hybrid Momentum (10%)
    candles = candle_store[symbol].get(tf, [])
    if len(candles) >= 5:
        last_c = candles[-1]
        is_uptrend = price > last_c["close"]
        if (direction == "UP" and is_uptrend) or (direction == "DOWN" and not is_uptrend):
            score += 10

    # 3. CVD Power & Divergence (20%)
    cvd = cvd_state.get(symbol, 0)
    if (direction == "UP" and cvd > 0) or (direction == "DOWN" and cvd < 0):
        score += 10
    if (direction == "UP" and cvd_div == "BULLISH_DIVERGENCE") or (direction == "DOWN" and cvd_div == "BEARISH_DIVERGENCE"):
        score += 10
        
    # 4. FVG & OTE Rejection (25%)
    fvg = active_fvg.get(symbol, {"type": "NONE"})
    if (direction == "UP" and fvg["type"] == "BULLISH") or (direction == "DOWN" and fvg["type"] == "BEARISH"):
        score += 10
    if ote_label != "NONE":
        score += 15
        
    # 5. Institutional POC (Point Of Control) (20%)
    if (direction == "UP" and poc_status == "REJECTING_UP") or (direction == "DOWN" and poc_status == "REJECTING_DOWN"):
        score += 20
    elif poc_status == "GRAVITATING":
        score += 10
        
    # 6. Wall Eating (Absorption) - HIGH ACCURACY SNIPER (25%)
    wall = live_l2_cache.get(symbol, {}).get("wall", {"type": "NONE", "size": "NONE", "intensity": 0.0, "last_ts": 0})
    wall_type = wall.get("type", "NONE")
    if wall_type and wall_type != "NONE":
        intensity = wall.get("intensity", 0.0)
        is_whale = intensity >= 80.0

        if (direction == "UP" and wall_type == "BEARISH_WALL") or (direction == "DOWN" and wall_type == "BULLISH_WALL"):
            score += 25 if is_whale else 15

    # ════════════════════════════════════════════════════════════
    # 🕯️ NEW #4: CANDLE PATTERN RECOGNITION (Engulfing + Pin Bar)
    # ════════════════════════════════════════════════════════════
    if len(candles) >= 3:
        c1 = candles[-2]  # Previous completed candle
        c2 = candles[-1]  # Latest completed candle
        c1_body = abs(c1["close"] - c1["open"])
        c2_body = abs(c2["close"] - c2["open"])
        c1_range = c1["high"] - c1["low"] if c1["high"] > c1["low"] else 0.00001
        c2_range = c2["high"] - c2["low"] if c2["high"] > c2["low"] else 0.00001

        # Bullish Engulfing: C2 engulfs C1 body & C2 is bullish
        is_bullish_engulf = (c2["close"] > c1["open"]) and (c2["open"] < c1["close"]) and (c2["close"] > c2["open"])
        # Bearish Engulfing: C2 engulfs C1 body & C2 is bearish
        is_bearish_engulf = (c2["close"] < c1["open"]) and (c2["open"] > c1["close"]) and (c2["close"] < c2["open"])
        # Pin Bar (Hammer/Shooting Star): Wick > 2x body
        c2_upper_wick = c2["high"] - max(c2["open"], c2["close"])
        c2_lower_wick = min(c2["open"], c2["close"]) - c2["low"]
        is_bull_pin = c2_lower_wick > 2.0 * c2_body and c2_body > 0
        is_bear_pin  = c2_upper_wick > 2.0 * c2_body and c2_body > 0

        if direction == "UP" and (is_bullish_engulf or is_bull_pin):
            score += 20
            pattern_label = "BULLISH_ENGULF" if is_bullish_engulf else "BULL_PIN_BAR"
        elif direction == "DOWN" and (is_bearish_engulf or is_bear_pin):
            score += 20
            pattern_label = "BEARISH_ENGULF" if is_bearish_engulf else "BEAR_PIN_BAR"
        else:
            pattern_label = "NONE"
    else:
        pattern_label = "NONE"

    # ════════════════════════════════════════════════════════════
    # 🪝 NEW #5: WICK REJECTION ANALYSIS (Institutional Traps)
    # ════════════════════════════════════════════════════════════
    if len(candles) >= 2:
        lc = candles[-1]
        lc_range = lc["high"] - lc["low"] if lc["high"] > lc["low"] else 0.00001
        lc_body  = abs(lc["close"] - lc["open"])
        upper_w  = lc["high"] - max(lc["open"], lc["close"])
        lower_w  = min(lc["open"], lc["close"]) - lc["low"]
        upper_ratio = upper_w / lc_range
        lower_ratio = lower_w / lc_range

        # Upper wick rejection (>55% = sellers took control at top)
        if direction == "DOWN" and upper_ratio > 0.55:
            score += 15  # Bearish wick rejection
        # Lower wick rejection (>55% = buyers absorbed at bottom)
        elif direction == "UP" and lower_ratio > 0.55:
            score += 15  # Bullish wick rejection
        # Doji at extreme: tiny body, big range
        elif lc_body < lc_range * 0.15:
            score += 5  # Indecision = potential reversal

    # ════════════════════════════════════════════════════════════
    # ⏱️ NEW #6: TEMPORAL HARMONICS (END-OF-CANDLE TRAPS)
    # ════════════════════════════════════════════════════════════
    # This logic is applied at the pulse-assembly level where time_left is known,
    # but we can check if a previous temporal trap was recorded recently.
    
    # ════════════════════════════════════════════════════════════
    # ⚖️ NEW #7: Wyckoff Effort vs Result (EvR / Absorption)
    # ════════════════════════════════════════════════════════════
    # Handled heavily by Wall Eating (which is our micro-EvR equivalent).
    
    # 🔱 NEW #3: MULTI-TF ALIGNMENT BONUS

    # ════════════════════════════════════════════════════════════
    tf_directions = []
    for chk_tf in ["1min", "3min", "5min"]:
        chk_pulse = neural_pulses.get(chk_tf, {})
        if chk_pulse.get("direction") in ["UP", "DOWN"]:
            tf_directions.append(chk_pulse["direction"])
    
    if len(tf_directions) == 3 and all(d == direction for d in tf_directions):
        score += 20  # All 3 TFs agree → CONFLUENCE BONUS
    elif len(tf_directions) >= 2 and tf_directions.count(direction) >= 2:
        score += 8   # 2 out of 3 agree

    # 7. Killzone Timing (10%)
    if killzone_active:
        score += 10
        
    return min(score, 100.0)

def calculate_fused_score(symbol, tf, ai_direction, price, prob_raw, l2_bias, ote_label="NONE", cvd_div="NONE", poc_status="NONE"):
    """
    The Master AI Fuser (V4.6): Stable Bias + Dynamic Alignment.
    - Direction (Arrow) remains locked to AI (.pth).
    - Probability (%) reflects 'Market Alignment' (Is the candle following the AI?).
    """
    # 1. Base Neural AI Score (0-100)
    ai_conf = abs(prob_raw - 0.5) * 2.0 
    ai_score = min(ai_conf * 100.0, 100.0)
    
    # 2. Get Real-Time Momentum
    momentum = calculate_momentum_intensity(symbol, price)
    m_type = momentum.get("type", "FLAT") # ROCKET, WATERFALL, FLAT
    
    # 3. Alignment Logic (The 'Sincerity' Factor)
    # If the market is moving against the AI brain, we drop the confidence significantly.
    alignment_multiplier = 1.0
    if ai_direction == "UP":
        if m_type == "WATERFALL": alignment_multiplier = 0.1 # Strong Mismatch
        elif m_type == "FLAT": alignment_multiplier = 0.6    # Sideways
    elif ai_direction == "DOWN":
        if m_type == "ROCKET": alignment_multiplier = 0.1    # Strong Mismatch
        elif m_type == "FLAT": alignment_multiplier = 0.6    # Sideways

    # 4. Final Calculation
    # We combine AI bias with real-time momentum alignment.
    fused = ai_score * alignment_multiplier
    
    # Add a tiny bit of technical confluence (5%)
    tech_score = calculate_micro_trigger(symbol, tf, ai_direction, l2_bias, price, ote_label, cvd_div, poc_status)
    fused = (fused * 0.95) + (min(tech_score, 100.0) * 0.05)
    
    return round(max(5.0, min(fused, 99.5)), 1)

def calculate_momentum_intensity(symbol, price):
    """V5.5 ALPHA PHYSICS: Fluid Mechanics (Viscosity, Pressure, Tension)."""
    now = time.time()
    t_stamps = tick_energy_tracker[symbol]
    p_stamps = price_window[symbol]
    
    t_stamps.append(now)
    p_stamps.append(price)
    
    # 🔱 ALPHA VELOCITY
    def get_vel(n):
        if len(p_stamps) < n: return 0.0
        return abs(p_stamps[-1] - list(p_stamps)[-n]) * 100000.0
    
    v15 = get_vel(15)
    
    # 🔱 FEAT[51]: Viscosity
    p_move = max(abs(p_stamps[-1] - list(p_stamps)[-20]) * 100000.0, 0.1)
    viscosity = 20.0 / p_move 
    
    # 🔱 FEAT[52]: Hydraulic Pressure
    l2 = live_l2_cache.get(symbol, {"imbalance": 0.5})
    imb = l2.get("imbalance", 0.5)
    pressure = (v15 * (1.0 + abs(imb - 0.5) * 2.5))
    
    # 🔱 Normalized Intensity
    raw_intensity = (pressure ** 1.1) / (viscosity + 0.5)
    k_factor = 280.0 
    power_score = (raw_intensity / (raw_intensity + k_factor)) * 100.0
    
    # Decay
    valid_pulses = [ts for ts in t_stamps if ts > (now - 1.5)]
    if not valid_pulses: power_score = 0.0
    
    level = "SMALL"
    if power_score > 85: level = "IMMINENT"
    elif power_score > 65: level = "HIGH"
    elif power_score > 30: level = "MEDIUM"
    
    recent = list(p_stamps)[-30:]
    live_dir = "UP" if recent[-1] > recent[0] else "DOWN"
    m_type = "FLAT"
    if power_score >= 10.0:
        m_type = "ROCKET" if live_dir == "UP" else "WATERFALL"
        
    return {
        "type": m_type, "level": level, "score": round(power_score, 1),
        "viscosity": round(viscosity, 2), "pressure": round(pressure, 2)
    }

def calculate_liquidity_vacuum(symbol):
    """HFT Pure Pip-Convexity: Measures Ticks required to move 1 Pipette (Path of Least Resistance)."""
    prices = list(price_window[symbol])[-150:] # Look at last 150 ticks
    if len(prices) < 50:
        return "NONE"
        
    up_ticks = down_ticks = 0
    up_dist = down_dist = 0.0
    last_dir = 1
    
    for i in range(1, len(prices)):
        delta = (prices[i] - prices[i-1]) * 100000.0 # Points / Pipettes
        if delta > 0:
            up_ticks += 1
            up_dist += delta
            last_dir = 1
        elif delta < 0:
            down_ticks += 1
            down_dist += abs(delta)
            last_dir = -1
        else:
            if last_dir == 1:
                up_ticks += 1
            else:
                down_ticks += 1
                
    up_ratio = up_ticks / max(up_dist, 0.1)
    down_ratio = down_ticks / max(down_dist, 0.1)
    
    # Needs at least 3x effort imbalance to declare a vacuum
    if up_ratio > down_ratio * 3.0 and down_ratio > 0:
        return "BEARISH_VACUUM" # Hard to go UP, Easy to go DOWN
    elif down_ratio > up_ratio * 3.0 and up_ratio > 0:
        return "BULLISH_VACUUM" # Hard to go DOWN, Easy to go UP
        
    return "NONE"

# ════════════════════════════════════════════════════════════
# 🤖 V3 ML DATASET HARVESTER
# ════════════════════════════════════════════════════════════
harvester_cache = {}

def harvest_hft_dataset(symbol, tf_min, closed_candle):
    """Saves tick-to-pip ratio features and the subsequent candle size for V3 AI training."""
    if tf_min not in [1, 3]: return
    
    key = f"{symbol}_{tf_min}"
    actual_pips = (closed_candle["close"] - closed_candle["open"]) * 10000.0
    
    # 1. If we have cached features from the PREVIOUS candle, we now have the label! Save to CSV.
    if key in harvester_cache:
        features = harvester_cache[key]
        # Append target
        row = [
            symbol, tf_min, features["time"], 
            features["up_ticks"], features["down_ticks"],
            round(features["up_dist"], 2), round(features["down_dist"], 2),
            round(features["velocity"], 2),
            round(features["ofi_accel"], 2),     # 🌪️ Secret 1: OFI
            round(features["hawkes_cluster"], 2),# 🌋 Secret 2: Hawkes
            round(actual_pips, 2)
        ]
        file_path = "hft_vacuum_dataset.csv"
        write_header = not os.path.exists(file_path)
        try:
            with open(file_path, "a", newline="") as f:
                writer = csv.writer(f)
                if write_header:
                    writer.writerow(["Symbol", "TF", "Timestamp", "UpTicks_15s", "DownTicks_15s", "UpDist_15s", "DownDist_15s", "Velocity_15s", "OFI_Accel", "Hawkes_Cluster", "Target_NextCandlePips"])
                writer.writerow(row)
        except Exception as e:
            print(f"  ❌ Harvester Error: {e}")
            
    # 2. Extract features from the LAST 15 SECONDS of the candle that just closed
    now = closed_candle["time"] / 1000.0
    t_stamps = tick_energy_tracker[symbol]
    p_stamps = price_window[symbol]
    
    valid_t = [t for t in t_stamps if now - 15.0 <= t <= now]
    valid_indices = [i for i, t in enumerate(t_stamps) if now - 15.0 <= t <= now]
    
    if len(valid_indices) < 5:
        if key in harvester_cache: del harvester_cache[key]
        return
        
    prices_15s = [p_stamps[i] for i in valid_indices]
    
    # Advanced OFI & Hawkes Splitting (First 7.5s vs Last 7.5s)
    mid_time = now - 7.5
    up_first = up_last = down_first = down_last = 0
    up_t = down_t = 0
    up_d = down_d = 0.0
    
    intervals_first = []
    intervals_last = []
    
    for i in range(1, len(prices_15s)):
        delta = (prices_15s[i] - prices_15s[i-1]) * 100000.0
        t_current = valid_t[i]
        t_gap = t_current - valid_t[i-1]
        
        is_last_half = t_current >= mid_time
        
        if is_last_half: intervals_last.append(t_gap)
        else: intervals_first.append(t_gap)
        
        if delta > 0:
            up_t += 1
            up_d += delta
            if is_last_half: up_last += 1 
            else: up_first += 1
        elif delta < 0:
            down_t += 1
            down_d += abs(delta)
            if is_last_half: down_last += 1 
            else: down_first += 1
            
    # 🌪️ OFI Acceleration (Is aggression increasing?)
    ofi_acceleration = (up_last - down_last) - (up_first - down_first)
    # 🌋 Hawkes Point Clustering (Is tick gap decaying? >1.0 means clusters are getting tighter)
    avg_gap_first = sum(intervals_first)/max(len(intervals_first), 1)
    avg_gap_last = sum(intervals_last)/max(len(intervals_last), 1)
    hawkes_cluster = avg_gap_first / max(avg_gap_last, 0.0001)

    # Store features for NEXT candle
    harvester_cache[key] = {
        "time": int(now),
        "up_ticks": up_t,
        "down_ticks": down_t,
        "up_dist": up_d,
        "down_dist": down_d,
        "velocity": len(valid_indices) / 15.0,
        "ofi_accel": float(ofi_acceleration),
        "hawkes_cluster": float(hawkes_cluster)
    }

# ══════════════════════════════════════════════════════════
# 🧠 BACKGROUND JSON PREDICTION CONSUMER
# ══════════════════════════════════════════════════════════
# The heavy AI computation (PyTorch) has been decoupled.
# We now read the latest predictions from predictions.json.

def load_external_predictions():
    """Reads AI output generated by the standalone predictor.py."""
    global neural_pulses, neural_pulse
    # 🔱 ATOMIC READ ATTEMPT (v7.1)
    file_path = "predictions.json"
    if not os.path.exists(file_path):
        return

    try:
        # We try to read the file. If it's being written to, json.load will fail.
        # This is expected behavior; we just skip this 1-sec pulse.
        with open(file_path, "r") as f:
            preds = json.load(f)
            
            with state_lock:
                # 🔱 ORIGINAL BASELINE: Map EURUSD predictions to the pulses
                target_symbol = "EURUSD"
                
                if target_symbol in preds:
                    symbol_preds = preds[target_symbol]
                    for tf_label, data in symbol_preds.items():
                        if tf_label in neural_pulses:
                            neural_pulses[tf_label] = data
                else:
                    for tf_label, data in preds.items():
                        if tf_label in neural_pulses:
                            neural_pulses[tf_label] = data
    except (json.JSONDecodeError, IOError):
        # Predictor is likely mid-write. We'll catch it on the next heartbeat.
        pass
    except Exception as e:
        print(f"  ⚠️ Prediction Load Error: {e}")

def start_json_consumer():
    """Starts the background thread to fetch predictions."""
    def consume_loop():
        while True:
            load_external_predictions()
            
            # 🔱 FORCEFUL PULSE: Send the latest neural_pulses to the dashboard every second
            # This ensures signals appear even if cTrader ticks are slow (low volatility)
            try:
                unified_data = {}
                with state_lock:
                    wall_data = live_l2_cache.get("EURUSD", {}).get("wall", {"type": "NONE", "size": "NONE", "intensity": 0})
                    for tf, data in neural_pulses.items():
                        filtered_wall = {"type": "NONE", "size": "NONE", "intensity": 0}
                        w_size = wall_data.get("size", "NONE")
                        
                        # 🔱 VISIBILITY ENGINE v7.2: Ensure Verdicts & Scanning are visible
                        if tf == "1min" and w_size != "NONE":
                           filtered_wall = wall_data 
                        elif tf == "3min" and (w_size in ["MED", "HIGH", "🧊 ICEBERG", "🚀 SWEEP", "SCANNING"] or "🎯 3M" in w_size or "🎯 5M" in w_size):
                           filtered_wall = wall_data
                        elif tf == "5min" and (w_size in ["HIGH", "🧊 ICEBERG", "🚀 SWEEP", "SCANNING"] or "🎯 5M" in w_size):
                           filtered_wall = wall_data
                           
                        unified_data[tf] = {**data, "wall": filtered_wall}
                    
                broadcast_to_ws({
                    "type": "pulses",
                    "data": unified_data,
                    "ts": datetime.now().strftime("%H:%M:%S")
                })
            except Exception as e:
                pass
                
            time.sleep(1) # check once per second
            
    threading.Thread(target=consume_loop, daemon=True).start()

start_json_consumer()

def calculate_ice_confluence():
    """Stricter MTF Confluence for 99% Gold Status."""
    symbol = "EURUSD"
    p1 = neural_pulses.get("1min", {}).get("direction", "NEUTRAL")
    p3 = neural_pulses.get("3min", {}).get("direction", "NEUTRAL")
    p5 = neural_pulses.get("5min", {}).get("direction", "NEUTRAL")
    
    if p1 != "NEUTRAL" and p1 == p3 == p5:
        dxy_align = (p1 == "UP" and dxy_trend == "BEARISH") or (p1 == "DOWN" and dxy_trend == "BULLISH")
        if dxy_align: return {"active": True, "direction": p1, "score": 99.0}
        return {"active": True, "direction": p1, "score": 85.0}
    return {"active": False, "direction": "NEUTRAL", "score": 0.0}


def update_active_fvgs(symbol, tf_label):
    """Detect new FVGs on candle close. Checks last 3 closed candles."""
    candles = candle_store[symbol][tf_label]
    if len(candles) < 3:
        return

    c1, c2, c3 = candles[-3], candles[-2], candles[-1]
    
    # Bullish FVG: Low(C3) > High(C1)
    if c3["low"] > c1["high"]:
        active_fvg[symbol] = {
            "type": "BULLISH",
            "gap": [c1["high"], c3["low"]],
            "tf": tf_label,
            "time": c2["time"]
        }
    # Bearish FVG: High(C3) < Low(C1)
    elif c3["high"] < c1["low"]:
        active_fvg[symbol] = {
            "type": "BEARISH",
            "gap": [c3["high"], c1["low"]],
            "tf": tf_label,
            "time": c2["time"]
        }

def mitigate_fvgs(symbol, price):
    """Check if price has filled/mitigated the active FVG."""
    curr = active_fvg[symbol]
    if curr["type"] == "NONE":
        return

    # If price enters the gap significantly, we consider it 'Mitigated' or 'Filled'
    # Simplified: if price crosses the furthest boundary of the gap
    if curr["type"] == "BULLISH":
        if price < curr["gap"][0]: # Price fell through the support gap
            active_fvg[symbol] = {"type": "NONE", "gap": []}
    elif curr["type"] == "BEARISH":
        if price > curr["gap"][1]: # Price broke through the resistance gap
            active_fvg[symbol] = {"type": "NONE", "gap": []}


def update_live_candle(symbol, price, timestamp_ms):
    """Update live forming candles from a new tick. Returns list of (tf_label, candle) that changed."""
    prev_price = last_price.get(symbol, price)
    tick_delta = 1 if price > prev_price else (-1 if price < prev_price else 0)
    last_price[symbol] = price
    
    # 💎 FIX: UPDATE GLOBAL SESSION CVD
    cvd_state[symbol] += tick_delta
    
    # Mitigation check on every tick
    mitigate_fvgs(symbol, price)
    
    changed = []

    for tf_min, (tf_label, _) in TIMEFRAME_CONFIG.items():
        if tf_min >= 1440:
            continue

        open_time = get_candle_open_time(timestamp_ms, tf_min)
        lc = live_candles[symbol].get(tf_min)

        if lc is None or lc["time"] != open_time:
            # New candle started — push old one to history
            if lc is not None:
                new_candle = {
                    "time": lc["time"],
                    "open": lc["open"],
                    "high": lc["high"],
                    "low": lc["low"],
                    "close": lc["close"],
                    "tick_delta": lc.get("tick_delta", 0),
                    "tick_volume": lc.get("tick_volume", 0),
                }
                
                # --- AUTO-VALIDATOR (ALL TFs EURUSD) ---
                if symbol == "EURUSD" and tf_label in ("1min", "3min", "5min"):
                    val = pending_validations.pop(lc["time"], None)
                    if val:
                        actual_move = new_candle["close"] - val["entry_price"]
                        is_win = (val["direction"] == "UP" and actual_move > 0) or \
                                 (val["direction"] == "DOWN" and actual_move < 0)
                        
                        outcome = "WIN" if is_win else "LOSS"
                        accuracy_stats["total"] += 1
                        if is_win:
                            accuracy_stats["wins"] += 1
                        else:
                            accuracy_stats["losses"] += 1
                        
                        accuracy_stats["total_pips"] += abs(actual_move) * 10000
                        accuracy_stats["win_rate"] = round((accuracy_stats["wins"] / accuracy_stats["total"]) * 100, 1)
                        save_stats()
                        
                        # Attach outcome to the candle for frontend history
                        new_candle["outcome"] = outcome
                        new_candle["pips_gained"] = round(abs(actual_move) * 10000, 2)
                        new_candle["pulse"] = val # Inject original prediction details
                        
                        print(f"  🏆 VALIDATION: {val['direction']} for {get_ist_time(lc['time'])} -> {outcome} ({new_candle['pips_gained']} pips)")
                        
                        # Broadcast the result
                        broadcast_to_ws({
                            "type": "accuracy_update",
                            "stats": accuracy_stats,
                            "last_result": {
                                "time": lc["time"],
                                "outcome": outcome,
                                "pips": new_candle["pips_gained"],
                                "direction": val["direction"],
                                "pulse": val,
                                "close": new_candle["close"] 
                            }
                        })

                candle_store[symbol][tf_label].append(new_candle)
                if len(candle_store[symbol][tf_label]) > 500:
                    candle_store[symbol][tf_label] = candle_store[symbol][tf_label][-500:]

                # 🤖 Harvest dataset for V3 ML Model
                harvest_hft_dataset(symbol, tf_min, new_candle)

                # Detect new FVG on this TF close
                update_active_fvgs(symbol, tf_label)

            live_candles[symbol][tf_min] = {
                "time": open_time,
                "open": price,
                "high": price,
                "low": price,
                "close": price,
                "tick_delta": tick_delta,
                "tick_volume": 1,
            }
            # Diagnostic for TF start
            print(f"  🕯️ [{symbol}] {tf_label} Candle Reset | Time: {get_ist_time(timestamp_ms)}")
        else:
            lc["high"] = max(lc["high"], price)
            lc["low"] = min(lc["low"], price)
            lc["close"] = price
            lc["tick_delta"] = lc.get("tick_delta", 0) + tick_delta
            lc["tick_volume"] = lc.get("tick_volume", 0) + 1

        # Build the current candle for this TF
        current = live_candles[symbol][tf_min]
        changed.append((tf_label, {
            "time": current["time"],
            "open": current["open"],
            "high": current["high"],
            "low": current["low"],
            "close": current["close"],
            "tick_delta": current.get("tick_delta", 0),
        }))

    return changed


def hydrate_candle_history():
    """Proactively load all saved candle history from disk on startup."""
    print("  📂 Hydrating candle history from disk...")
    for symbol in SYMBOLS.values():
        config_items = list(TIMEFRAME_CONFIG.values())
        for tf_item in config_items:
            tf_label = tf_item[0]
            filename = f"candles_{symbol.lower()}_{tf_label.lower()}.json"
            if os.path.exists(filename):
                try:
                    with open(filename, "r") as f:
                        data = json.load(f)
                        candle_store[symbol][tf_label] = data
                        print(f"    ✅ [{symbol}] Loaded {len(data)} candles for {tf_label}")
                except Exception as e:
                    print(f"    ⚠️ Error loading {filename}: {e}")

def get_full_candles(symbol, tf_label):
    """Get historical + current live candle for a symbol/tf."""
    data = list(candle_store[symbol][tf_label])
    print(f"  🎬 [{symbol}] Sending {len(data)} historical candles for {tf_label}")
    return data


# ══════════════════════════════════════════════════════════
# 📡 CTRADER TWISTED CLIENT (runs in background thread)
# ══════════════════════════════════════════════════════════

def broadcast_to_ws(message_dict):
    """Queue a message for all WebSocket clients."""
    global ws_clients
    msg = json.dumps(message_dict)
    dead = set()
    for ws_info in list(ws_clients):
        try:
            loop, ws = ws_info
            asyncio.run_coroutine_threadsafe(ws.send_text(msg), loop)
        except Exception:
            dead.add(ws_info)
    ws_clients.difference_update(dead)  # in-place removal avoids rebinding global


def start_ctrader_thread():
    """Start the cTrader Twisted reactor in a background thread."""
    global TIMEFRAME_CONFIG, ctrader_connected

    if not CTRADER_AVAILABLE:
        print("❌ cTrader API not installed. Install with: pip install ctrader-open-api")
        return

    global client
    # User's account (46809331) is provisioned on the DEMO environment
    client = Client(EndPoints.PROTOBUF_DEMO_HOST, EndPoints.PROTOBUF_PORT, TcpProtocol)
    # Expansion for 90% accuracy (MTF Trends)
    TIMEFRAME_CONFIG.update({
        1: ("1min", ProtoOATrendbarPeriod.M1),
        3: ("3min", ProtoOATrendbarPeriod.M3),
        5: ("5min", ProtoOATrendbarPeriod.M5),
        15: ("15min", ProtoOATrendbarPeriod.M15),
        60: ("1hour", ProtoOATrendbarPeriod.H1),
    })

    # Standard cTrader ProtoOATickDataType BID = 1
    BID = 1

    def handle_historical_ticks(msg, symbol):
        """🔱 DIRECT CALLBACK: Processes historical ticks with guaranteed symbol context."""
        if not symbol: return
        ticks = getattr(msg, 'tickData', [])
        if not ticks: 
            print(f"  ⚠️  [RECALL] {symbol}: No historical ticks found.")
            return
        
        bulk_data = []
        now_ms = int(time.time() * 1000)
        # cTrader ticks are relative or absolute. V3.9.1 needs [bid, ask, bid_v, ask_v, ts_ms]
        for i, t in enumerate(ticks):
            p = t.tick / (1000.0 if symbol == "DXY" else 100000.0)
            ts = now_ms - ((len(ticks) - i) * 100)
            bulk_data.append([p, p + 0.0001, 10.0, 10.0, ts])
        
        for entry in bulk_data[-WINDOW_SIZE:]:
            tick_history[symbol].append(entry)
        
        print(f"  📥 [RECALL] {symbol}: Hydrated {len(bulk_data)} ticks. Physics ENGINE ARMED.")

        # 🔱 Instant Predictor Ignition: Dump history to JSON immediately
        try:
            with open("live_ticks.json", "w") as f:
                json.dump({
                    symbol: {
                        "ticks": list(tick_history[symbol]),
                        "price": bulk_data[-1][0],
                        "ts": int(time.time() * 1000),
                        "count": len(tick_history[symbol])
                    }
                }, f)
            print(f"  🔥 [IGNITION] {symbol} buffer dumped to JSON. Predictor should start NOW.")
        except Exception:
            pass


    def errback_handler(failure):
        err = str(failure.value)
        # Catch 'NoTransition' and 'Timeout' gracefully
        if "NoTransition" in err or "TimeoutError" in err or "CancelledError" in err:
            print(f"  ⏳ [LATEST] Network Handshake Jitter ({err}). Still alive...")
            if "TimeoutError" in err:
                print("  💡 RELAUNCH TIP: Increase staggered delay (v6.9) or check internet stability.")
            return 
        print(f"  ⚠️ cTrader Request Error: {err}")

    def on_connected(client):
        global ctrader_connected
        ctrader_connected = True
        print("🌐 [BRIDGE] Connected to cTrader API. Waiting for handshake stabilization...", flush=True)
        
        # 🔱 SAFETY GAP: Wait 2s before sending version request to stabilize SSL
        def stabilized_start():
            print("🚀 [BRIDGE] Stabilized. Sending Version Request...", flush=True)
            req = ProtoOAVersionReq()
            client.send(req, responseTimeoutInSeconds=30).addErrback(errback_handler)
        
        twisted_reactor.callLater(2, stabilized_start)

    def on_disconnected(client, reason):
        global ctrader_connected
        ctrader_connected = False
        print(f"🔌 [BRIDGE] Disconnected: {reason}. Reconnecting in 15s...", flush=True)
        # Higher delay for Mac stability
        twisted_reactor.callLater(15, client.startService)

    def on_message(client, message):
        global active_account_id, ctrader_connected, broker_time_offset
        msg = Protobuf.extract(message)


        if isinstance(msg, ProtoHeartbeatEvent):
            # 💓 Keep-Alive Received (Broker Ping)
            pass

        elif isinstance(msg, ProtoOAVersionRes):
            req = ProtoOAApplicationAuthReq()
            req.clientId = CLIENT_ID
            req.clientSecret = CLIENT_SECRET
            client.send(req, responseTimeoutInSeconds=30).addErrback(errback_handler)

        elif isinstance(msg, ProtoOAApplicationAuthRes):
            print("  ✅ App Authenticated")
            req = ProtoOAGetAccountListByAccessTokenReq()
            req.accessToken = ACCESS_TOKEN
            client.send(req, responseTimeoutInSeconds=30).addErrback(errback_handler)

        elif isinstance(msg, ProtoOAGetAccountListByAccessTokenRes):
            if not msg.ctidTraderAccount:
                print("  ❌ No accounts found!")
                return
            
            # Use the first available account
            active_account_id = msg.ctidTraderAccount[0].ctidTraderAccountId

            print(f"  ✅ Target Account Found: {active_account_id}")
            req = ProtoOAAccountAuthReq()
            req.ctidTraderAccountId = active_account_id
            req.accessToken = ACCESS_TOKEN
            # Mute the errback to prevent connection drop on minor timeouts
            client.send(req, responseTimeoutInSeconds=30).addErrback(lambda f: None)


        elif isinstance(msg, ProtoOAAccountAuthRes):
            ctrader_connected = True
            print(f"  ✅ Account Authorized")
            # 🔱 Phase 1: Dynamic Symbol Discovery
            req = ProtoOASymbolsListReq()
            req.ctidTraderAccountId = active_account_id
            
            # includeSymbolEntities causes AttributeError in this library version
            # req.includeSymbolEntities = True 
            
            client.send(req, responseTimeoutInSeconds=30).addErrback(errback_handler)

        elif isinstance(msg, ProtoOASymbolsListRes):
            print(f"  📡 Discovery: Received {len(msg.symbol)} symbols from broker")
            mapped_targets = set()
            for sym in msg.symbol:
                name = sym.symbolName.upper()
                for target in TARGET_SYMBOLS:
                    # Fuzzy match: "EURUSD" in "EURUSD.m" or "EURUSD"
                    # But ONLY map the first one found to avoid duplicates
                    if target in name and target not in mapped_targets:
                        SYMBOLS[sym.symbolId] = target # Store as clean name
                        SYMBOL_NAME_TO_ID[target] = sym.symbolId
                        mapped_targets.add(target)
                        print(f"  🎯 High-Speed Mapping: {sym.symbolName} -> ID {sym.symbolId} (Mapped to {target})")

            # 🔱 Phase 2: Staggered Subscription (The Radio Tuning)
            delay_sec = 2.0
            for sid, name in SYMBOLS.items():
                # 🔱 Step 1: Subscribe to live spots (L1)
                sub_req = ProtoOASubscribeSpotsReq()
                sub_req.ctidTraderAccountId = active_account_id
                sub_req.symbolId.append(sid)
                twisted_reactor.callLater(delay_sec, client.send, sub_req, responseTimeoutInSeconds=120)
                print(f"  🎬 Radio Tuning (L1): {name} in {delay_sec}s")

                # 🔱 Step 2: Subscribe to Depth (L2 - The Wall Data)
                depth_req = ProtoOASubscribeDepthQuotesReq()
                depth_req.ctidTraderAccountId = active_account_id
                depth_req.symbolId.append(sid)
                twisted_reactor.callLater(delay_sec + 2.0, client.send, depth_req, responseTimeoutInSeconds=120)
                print(f"  🎬 Depth Tuning (L2): {name} in {delay_sec + 2.0}s")
                
                delay_sec += 6.0 # Higher staggered delay (v6.9) to prevent TimeoutError: 60

            # 🔱 Phase 3: MTF Trendbar Sync (Optional)
            local_now_ms = int(time.time() * 1000)
            for tf_min, (tf_label, period_enum) in TIMEFRAME_CONFIG.items():
                if tf_min >= 1440: continue
                # Trendbars are initialized later or on-demand to maintain bridge stability
                delay_sec += 1.0







        elif isinstance(msg, ProtoOAGetTickDataRes):
            # 🔱 Replaced by handle_historical_ticks direct callback
            pass
        
        elif isinstance(msg, ProtoOASpotEvent):
            symbol = SYMBOLS.get(msg.symbolId)
            if not symbol: return

            # 🔱 ROBUST PRICE EXTRACTION (RADIO RECEIVER)
            raw_p = msg.bid or msg.ask or msg.lastPrice
            if not raw_p: return
            
            price = raw_p / 100000.0
            if symbol == "DXY": price = raw_p / 1000.0
            
            ts_ms = get_synced_time()
            dt_now = datetime.fromtimestamp(ts_ms / 1000.0)
            cur_min = dt_now.minute
            cur_sec = dt_now.second
            
            # Boundary Math
            elapsed_3m = (cur_min % 3) * 60 + cur_sec
            elapsed_5m = (cur_min % 5) * 60 + cur_sec
            
            global last_market_tick_time
            last_market_tick_time = time.time()

            # 📊 FAST TICK COLLECTION (Radio Mode)
            with state_lock:
                l2_m = calculate_order_book_metrics(symbol)
                divisor = 1000.0 if symbol == "DXY" else 100000.0
                bid_p = (msg.bid / divisor) if msg.bid else price
                ask_p = (msg.ask / divisor) if msg.ask else price
                    
                tick_history[symbol].append([
                    bid_p, 
                    ask_p, 
                    float(l2_m.get("top_bid", 1.0)), 
                    float(l2_m.get("top_ask", 1.0)),
                    ts_ms
                ])
                # 🚀 PHYSICS DECOUPLED: Logic now handled by background heartbeat (Throttled)



            # Round to 1 pip bucket (e.g. 1.15504 -> 1.1550)
            bucket = round(price, 4)
            volume_profile[symbol][bucket] += 1
            
            # Dynamically update the POC if this bucket crosses the leading bucket
            curr_poc = daily_poc[symbol]
            if curr_poc == 0.0 or volume_profile[symbol][bucket] > volume_profile[symbol][curr_poc]:
                daily_poc[symbol] = bucket
            
            # 📈 UPDATE DAILY HIGH/LOW & ⚓ SWEEP DETECTION
            if price > daily_high[symbol]:
                daily_high[symbol] = price
            if price < daily_low[symbol]:
                daily_low[symbol] = price
            
            # 🌐 SMT DIVERGENCE ENGINE (Internal Check)
            if symbol in ["EURUSD", "GBPUSD"]:
                eur_h, eur_l = daily_high["EURUSD"], daily_low["EURUSD"]
                gbp_h, gbp_l = daily_high["GBPUSD"], daily_low["GBPUSD"]
                
                # 🔱 OPERATOR SENTINEL: REJECTION CONFIRMATION LOGIC (V4.2 - Stable)
                trap_type = "NONE"
                
                # Check for Initial Sweeps (Price going OUTSIDE)
                if prev_day_range["high"] > 0 and price > prev_day_range["high"]: level_sweeps[symbol]["daily_high"] = True
                if prev_day_range["low"] > 0 and price < prev_day_range["low"]: level_sweeps[symbol]["daily_low"] = True
                if asian_range["high"] > 0 and price > asian_range["high"]: level_sweeps[symbol]["asian_high"] = True
                if asian_range["low"] > 0 and price < asian_range["low"]: level_sweeps[symbol]["asian_low"] = True

                # Check for Confirmed Traps (Price returning INSIDE after a Sweep)
                if level_sweeps[symbol]["daily_high"] and price < prev_day_range["high"]:
                    trap_type = "⚠️ BEARISH TRAP (Daily High Rejection)"
                    level_sweeps[symbol]["daily_high"] = False # Reset
                elif level_sweeps[symbol]["daily_low"] and price > prev_day_range["low"]:
                    trap_type = "⚠️ BULLISH TRAP (Daily Low Rejection)"
                    level_sweeps[symbol]["daily_low"] = False
                elif level_sweeps[symbol]["asian_high"] and price < asian_range["high"]:
                    trap_type = "⚠️ BEARISH TRAP (Asian High Rejection)"
                    level_sweeps[symbol]["asian_high"] = False
                elif level_sweeps[symbol]["asian_low"] and price > asian_range["low"]:
                    trap_type = "⚠️ BULLISH TRAP (Asian Low Rejection)"
                    level_sweeps[symbol]["asian_low"] = False

                # Only update if a trap is confirmed OR if the last one timed out
                if trap_type != "NONE":
                    liquidity_sweeps[symbol] = {"type": trap_type, "timestamp": ts_ms}
                    print(f"  🛡️ [SENTINEL CONFIRMED] {symbol}: {trap_type}")
                elif ts_ms - liquidity_sweeps[symbol].get("timestamp", 0) > 120000:
                    liquidity_sweeps[symbol] = {"type": "NONE", "timestamp": 0}

                if eur_h > 0 and gbp_h > 0:
                    # BULLISH SMT: EUR makes naya Low, GBP nahi maarta Low ➔ REVERSAL UP
                    if symbol == "EURUSD" and price < eur_l and gbp_l > daily_low["GBPUSD"]:
                        smt_status["EURUSD"] = "BULLISH"
                    # BEARISH SMT: EUR makes naya High, GBP nahi maarta High ➔ REVERSAL DOWN
                    elif symbol == "EURUSD" and price > eur_h and gbp_h < daily_high["GBPUSD"]:
                        smt_status["EURUSD"] = "BEARISH"
                    else:
                        smt_status["EURUSD"] = "NONE"

                # 📊 UPDATE VWAP

                # 📊 UPDATE VWAP
                vol_increment = 1
                vwap_data[symbol]["cum_vol"] += vol_increment
                vwap_data[symbol]["cum_pv"] += price * vol_increment
                vwap_data[symbol]["vwap"] = vwap_data[symbol]["cum_pv"] / max(vwap_data[symbol]["cum_vol"], 1)

                # 🔱 PHYSICS TRIGGER: Moved to Heartbeat Loop for Stability
                # 🔱 Cleaner V3.9.1 Live Monitoring
                # (Silenced for cleaner console, checks handled by dashboard)
                pass


                # Update candles for all timeframes
                changed = update_live_candle(symbol, price, ts_ms)

                tf3_ms = 3 * 60 * 1000
                candle3_open = (ts_ms // tf3_ms) * tf3_ms
                time_left_3  = candle3_open + tf3_ms - ts_ms  # ms until 3min close

                # Broadcast live tick — EURUSD ONLY (no GBPUSD in tick feed)
                if symbol == "EURUSD":
                    # Attach latest live imbalance from cache
                    l2 = live_l2_cache.get(symbol, {"imbalance": 0.0})
                    broadcast_to_ws({
                        "type": "tick_raw",
                        "symbol": symbol,
                        "price": price,
                        "ts": get_ist_time(),
                        "time_left_ms": time_left_3,
                        "imbalance": l2["imbalance"],
                        "broker_offset": broker_time_offset,
                        "pulses": {tf_k: dict(neural_pulses.get(tf_k, {})) for tf_k in ["1min", "3min", "5min"]},
                        "poc_price": daily_poc.get(symbol, 0.0),
                        "wall": live_l2_cache.get(symbol, {}).get("wall", {"type": "NONE", "size": "NONE"}),
                        "fvg": active_fvg.get(symbol, [])
                    })

                # Broadcast candle updates per timeframe
                for tf_label, candle in changed:
                    tf_min_map = {v[0]: k for k, v in TIMEFRAME_CONFIG.items()}
                    tf_min_val = tf_min_map.get(tf_label, 3)
                    tf_ms_val  = tf_min_val * 60 * 1000
                    next_candle_time_s = (candle["time"] + tf_ms_val) // 1000

                    # Attach prediction ghost candle for all EURUSD TFs
                    pred = None
                    if symbol == "EURUSD" and tf_label in ("1min", "3min", "5min"):
                        tf_pulse = neural_pulses.get(tf_label, {})
                        # Apply V4.5 Stable Fusion: Direction is FIXED to AI Brain
                        ai_dir = tf_pulse.get("direction", "NEUTRAL")
                        ai_prob_raw = tf_pulse.get("probability", 50.0) / 100.0
                        
                        fused_confidence = calculate_fused_score(
                            symbol, tf_label, ai_dir, price, ai_prob_raw,
                            live_l2_cache.get(symbol, {}).get("imbalance", 0.0),
                            tf_pulse.get("ote", {}).get("label", "NONE"),
                            tf_pulse.get("cvd_divergence", "NONE"),
                            tf_pulse.get("poc", {}).get("status", "NONE")
                        )
                        
                        # Overwrite the pulse with stable fuser data
                        tf_pulse["direction"] = ai_dir # Locked
                        tf_pulse["probability"] = fused_confidence # Market Alignment Meter
                        
                        # 🛑 MASTER COMBO: Inject Physics Radar Alert for Visual Alignment
                        v_data = live_l2_cache.get(symbol, {}).get("wall", {}).get("victory_data", {})
                        tf_pulse["physics_radar"] = v_data.get(f"{tf_label}_radar", "NONE")
                        
                        raw_pred = tf_pulse.get("pred_candle")
                        if raw_pred:
                            pred = dict(raw_pred)
                            pred["time"] = next_candle_time_s
                            # RE-ANCHOR: Always use current live price as open to prevent chart zoom-out
                            # The pred_candle may have been computed when price was different
                            tf_direction = tf_pulse.get("direction", "NEUTRAL")
                            pip_size = 0.00001
                            pred_pips = abs(tf_pulse.get("predicted_pips", 0.0)) * pip_size
                            pred["open"]  = round(price, 5)
                            pred["close"] = round(price + pred_pips, 5) if tf_direction == "UP" else round(price - pred_pips, 5)
                            pred["high"]  = round(max(pred["open"], pred["close"]) + pred_pips * 0.2, 5)
                            pred["low"]   = round(min(pred["open"], pred["close"]) - pred_pips * 0.2, 5)

                    # Multi-TF Spike Ratio Calculation (Unified Confluence)
                    tf_spikes = {}
                    for tm, (tfl, _) in TIMEFRAME_CONFIG.items():
                        history_vol = [c.get("tick_volume", 0) for c in candle_store[symbol][tfl][-20:]]
                        # ENFORCE MINIMUM BASELINE: Prevents astronomical numbers if history is empty or zero
                        avg_v = max(np.mean(history_vol), 5.0) if history_vol else 5.0
                        
                        # Get current live candle for this TF
                        curr_lc = live_candles[symbol].get(tm)
                        curr_v = float(curr_lc.get("tick_volume", 0) if curr_lc else 0)
                        
                        # CALC: Current / Baseline (Capped at 1000x to prevent UI overflow)
                        ratio = min(curr_v / (avg_v + 1e-8), 1000.0)
                        tf_spikes[tfl] = round(ratio, 2)

                    # Unified Intensity Score (Average)
                    unified_spike = round(np.mean(list(tf_spikes.values())), 2)
                    
                    # Sniper Intensity (Holy Grail - Brutal Minimum)
                    sniper_spike = round(min(tf_spikes.values()) if tf_spikes else 1.0, 2)
                    
                    # SNIPER WINDOW LOGGING (Only fires 5s before 3min close)
                    # This reduces terminal noise and focuses on the entry window.
                    if symbol == "EURUSD" and tf_label == "3min":
                        is_sniper_window = (0 < time_left_3 <= 5000)
                        if is_sniper_window:
                            print(f"\n🎯 [SNIPER RADAR] EURUSD T-{time_left_3//1000}s | Sniper={sniper_spike}x "
                                  f"| AvgMTF={unified_spike}x | {tf_spikes}")
                        elif int(time.time()) % 10 == 0: # Periodic heartbeat every 10s
                            print(f"📊 [MTF Heartbeat] {symbol} Sniper: {sniper_spike}x | {tf_spikes}")

                    # DETECT PATTERN (3min)
                    pattern_name = neural_pulse.get("pattern", "None")

                    broadcast_to_ws({
                        "type": "tick",
                        "symbol": symbol,
                        "tf": tf_label,
                        "candle": candle,
                        "price": price,
                        "pred_candle": pred,
                        "time_left_ms": time_left_3 if tf_label == "3min" else None,
                        "tf_spikes": tf_spikes,
                        "unified_spike": unified_spike,
                        "sniper_spike": sniper_spike,
                        "pattern": pattern_name,
                        "pulse": neural_pulses.get(tf_label, {}), # 🔱 V3.9.1 Digital Twin Data
                        "signal_locked": len(tick_history[symbol]) >= WINDOW_SIZE,
                        "sniper_ready": (-10000 <= (time_left_3 or 99999) <= 5000),
                        "spike_ratio": tf_spikes.get(tf_label, 1.0),
                        "sentinel": {
                            "trap": liquidity_sweeps[symbol]["type"],
                            "is_active": (ts_ms - liquidity_sweeps[symbol]["timestamp"] < 120000), # 2 Minute Sticky
                            "pd_high": prev_day_range["high"],
                            "pd_low": prev_day_range["low"],
                            "asian_high": asian_range["high"],
                            "asian_low": asian_range["low"]
                        }
                    })

        elif isinstance(msg, ProtoOADepthEvent):
            symbol = SYMBOLS.get(msg.symbolId)
            if not symbol: return
            
            with state_lock:
                book = order_books[symbol]
                current_trap = "None"
                
                # --- SPOOFING DETECTION (Incremental) ---
                for q in msg.newQuotes:
                    if q.HasField("bid"):
                        v_old = book["bids"].get(q.bid, 0)
                        v = q.size
                        if v_old >= WHALE_WALL_THRESHOLD:
                            if v < v_old * 0.4:
                                current_trap = "⚠️ SPOOF DETECTED (Whale BUY Wall Pulled)"
                                spoof_alert_counter[symbol] = 10 
                                neural_pulse["spoof_price"] = q.bid
                                neural_pulse["spoof_type"] = "BUY"
                            elif v > v_old * 1.5:
                                current_trap = "🧊 ICEBERG (Whale Absorbing BUY)"
                                spoof_alert_counter[symbol] = 10 
                                neural_pulse["spoof_price"] = q.bid
                                neural_pulse["spoof_type"] = "BUY"
                        book["bids"][q.bid] = q.size
                        
                    if q.HasField("ask"):
                        v_old = book["asks"].get(q.ask, 0)
                        v = q.size
                        if v_old >= WHALE_WALL_THRESHOLD:
                            if v < v_old * 0.4:
                                current_trap = "⚠️ SPOOF DETECTED (Whale SELL Wall Pulled)"
                                spoof_alert_counter[symbol] = 10 
                                neural_pulse["spoof_price"] = q.ask
                                neural_pulse["spoof_type"] = "SELL"
                            elif v > v_old * 1.5:
                                current_trap = "🧊 ICEBERG (Whale Absorbing SELL)"
                                spoof_alert_counter[symbol] = 10 
                                neural_pulse["spoof_price"] = q.ask
                                neural_pulse["spoof_type"] = "SELL"
                        book["asks"][q.ask] = q.size

                for p in msg.deletedQuotes:
                    # Deleted quote means size dropped to 0!
                    v_old_bid = book["bids"].get(p, 0)
                    if v_old_bid >= WHALE_WALL_THRESHOLD:
                        current_trap = "⚠️ SPOOF DETECTED (Whale BUY Wall Pulled)"
                        spoof_alert_counter[symbol] = 10 
                        neural_pulse["spoof_price"] = p
                        neural_pulse["spoof_type"] = "BUY"
                    book["bids"].pop(p, None)
                    
                    v_old_ask = book["asks"].get(p, 0)
                    if v_old_ask >= WHALE_WALL_THRESHOLD:
                        current_trap = "⚠️ SPOOF DETECTED (Whale SELL Wall Pulled)"
                        spoof_alert_counter[symbol] = 10 
                        neural_pulse["spoof_price"] = p
                        neural_pulse["spoof_type"] = "SELL"
                    book["asks"].pop(p, None)

                if spoof_alert_counter[symbol] > 0:
                    spoof_alert_counter[symbol] -= 1
                
                if current_trap != "None":
                    neural_pulse["trap"] = current_trap
                    print(f"  👻 [SPOOF LOG] {symbol}: {current_trap}")
                    # NOTE: We do NOT write to live_l2_cache wall here.
                    # SPOOF events fire many times/sec and bypass the Time Lock, causing flicker.
                    # The 'trap' field in neural_pulse is displayed in the UI separately.

                # UPDATE LIVE L2 CACHE - Preserve wall state from tick absorption detection!
                metrics = calculate_order_book_metrics(symbol)
                existing_wall = live_l2_cache[symbol].get("wall", {"type": "NONE", "size": "NONE", "last_ts": 0})
                live_l2_cache[symbol] = {**metrics, "wall": existing_wall}
                l2_flow_sequence[symbol].append(metrics["imbalance"])

        elif isinstance(msg, ProtoOAGetTrendbarsRes):
            symbol = SYMBOLS.get(msg.symbolId)
            if not symbol: return

            # SYNC BROKER TIME: Use the latest trendbar timestamp to update our global offset
            if msg.trendbar:
                latest_b = msg.trendbar[-1]
                # End of latest bar in minutes * 60 * 1000
                broker_now_ms = latest_b.utcTimestampInMinutes * 60 * 1000
                # Approximate current broker time = end of last bar
                # (Note: trendbars are sent upon closure or startup history)
                # If this was history, the latest trendbar is usually the current candle start
                local_now_ms = int(time.time() * 1000)
                broker_time_offset = broker_now_ms - local_now_ms
                print(f"  🕰️ Broker offset updated: {broker_time_offset}ms")

            period_map = {v[1]: (v[0], k) for k, v in TIMEFRAME_CONFIG.items()}
            info = period_map.get(msg.period)
            if not info:
                return

            tf_label, tf_min = info
            candles = []
            for b in msg.trendbar:
                low = b.low / 100000.0
                open_p = low + (b.deltaOpen / 100000.0)
                high_p = low + (b.deltaHigh / 100000.0)
                close_p = low + (b.deltaClose / 100000.0)
                ts_ms = b.utcTimestampInMinutes * 60 * 1000
                candles.append({
                    "time": ts_ms,
                    "open": open_p,
                    "high": high_p,
                    "low": low,
                    "close": close_p,
                    "tick_delta": 0,
                })

            # MERGE API history with disk history (prefer API/Live for fresh closes)
            existing = {c["time"]: c for c in candle_store[symbol][tf_label]}
            for c in candles:
                existing[c["time"]] = c
            
            merged = sorted(existing.values(), key=lambda x: x["time"])
            candle_store[symbol][tf_label] = merged[-1000:] # Keep last 1000
            print(f"  ✅ {symbol} {tf_label}: {len(merged)} total candles (API merged)")

            # 🔱 PHASE 4: INSTITUTIONAL LEVEL HYDRATION (Sentinel V4.0)
            if tf_label == "1hour" and len(merged) > 24:
                # Calculate Previous Day High/Low from last 24 H1 candles
                # (Simple proxy, can be refined with D1 bars)
                pd_candles = merged[-48:-24] if len(merged) >= 48 else merged[:-24]
                if pd_candles:
                    prev_day_range["high"] = max(c["high"] for c in pd_candles)
                    prev_day_range["low"] = min(c["low"] for c in pd_candles)
                    print(f"  🛡️ [SENTINEL] {symbol} Prev Day Range: {prev_day_range['low']} - {prev_day_range['high']}")

            # Calculate Asian Range (Approx 00:00 to 06:00 UTC)
            # Find candles where hour is 0-6
            if tf_label == "15min":
                asian_candles = []
                for c in merged:
                    dt = datetime.fromtimestamp(c["time"]/1000, tz=timezone.utc)
                    if 0 <= dt.hour < 6:
                        asian_candles.append(c)
                if asian_candles:
                    asian_range["high"] = max(c["high"] for c in asian_candles)
                    asian_range["low"] = min(c["low"] for c in asian_candles)
                    print(f"  🛡️ [SENTINEL] {symbol} Asian Range: {asian_range['low']} - {asian_range['high']}")


            if tf_min == 3:
                generate_historical_pulses(symbol, tf_label)

            # Broadcast new history to clients to trigger chart refresh
            broadcast_to_ws({
                "type": "history",
                "symbol": symbol,
                "tf": tf_label,
                "candles": get_full_candles(symbol, tf_label),
            })

        elif isinstance(msg, ProtoOAErrorRes):
            print(f"  ❌ cTrader Error (OA): {msg.errorCode} - {msg.description}")

        elif isinstance(msg, ProtoErrorRes):
            print(f"  ❌ cTrader Error (Generic): {msg.errorCode} - {msg.description}")

        else:
            # We don't need to print all unknown messages, but if it's an error not caught above, we should log it
            if hasattr(msg, 'errorCode'):
                print(f"  ❌ Unknown Error Msg: {msg}")

    client.setConnectedCallback(on_connected)
    client.setDisconnectedCallback(on_disconnected)
    client.setMessageReceivedCallback(on_message)

    def predict_heartbeat():
        global last_market_tick_time
        
        # 🔴 Prevent hallucinating predictions when market is closed (weekend/holidays)
        # If no ticks received for 120 seconds, pause the AI engine.
        if time.time() - last_market_tick_time > 120:
            return
            
        symbol = "EURUSD"
        ts_ms = get_synced_time()
        price = last_price.get(symbol, 0)

        # Loop over all prediction timeframes
        for tf_min in [1, 3, 5]:
            try:
                tf_label = TIMEFRAME_CONFIG[tf_min][0]  # "1min", "3min", "5min"
                tf_ms = tf_min * 60 * 1000
                candle_open = (ts_ms // tf_ms) * tf_ms
                time_left = candle_open + tf_ms - ts_ms

                # Inference logic is entirely decoupled — predictor.py handles it
                # We simply read what the predictor exports in predict_heartbeat.
                pass

                # SNIPER WINDOW: Fire prediction in last 5 seconds of each TF
                if 0 < time_left <= 5000 and last_predicted_candle_tf[symbol][tf_min] != candle_open:
                    last_predicted_candle_tf[symbol][tf_min] = candle_open
                    if price > 0:
                        target_candle_time = candle_open + tf_ms
                        
                        # Get the pulse data for this TF
                        pulse_data = neural_pulses.get(tf_label, {})
                        
                        # Broadcast prediction with TF tag
                        broadcast_to_ws({
                            "type": "prediction",
                            "symbol": symbol,
                            "tf": tf_label,
                            "pulse": pulse_data,
                            "price": price,
                            "target_time": target_candle_time,
                            "fired_at_close": True,
                            "server_ts": get_synced_time()
                        })

                        # Add to Pending Validations
                        pending_validations[target_candle_time] = {
                            "direction": pulse_data.get("direction"),
                            "entry_price": price,
                            "probability": pulse_data.get("probability"),
                            "timestamp": datetime.now(IST).isoformat(),
                            "tf": tf_label,
                            "pips": pulse_data.get("pips", 0.0),
                            "predicted_pips": pulse_data.get("predicted_pips", 0.0)
                        }

                        # Save Persistent History
                        try:
                            history_file = "sniper_history.json"
                            history_entry = {
                                "timestamp": datetime.now(IST).isoformat(),
                                "symbol": symbol,
                                "tf": tf_label,
                                "direction": pulse_data.get("direction"),
                                "probability": pulse_data.get("probability"),
                                "physics_radar": pulse_data.get("physics_radar", "NONE"),
                                "mfi": pulse_data.get("mfi", 0.0),
                                "pressure": pulse_data.get("pressure", 0.0),
                                "stop_hunt": pulse_data.get("stop_hunt", "NONE"),
                                "force_vector": pulse_data.get("force_vector", "NEUTRAL"),
                                "predicted_pips": pulse_data.get("predicted_pips"),
                                "price": price,
                                "wall": live_l2_cache.get(symbol, {}).get("wall", {"type": "NONE", "size": "NONE"}),
                                "fvg": active_fvg[symbol],
                                "dxy": {"trend": dxy_trend, "price": dxy_last_price},
                                "sweep": liquidity_sweeps[symbol],
                                "momentum": pulse_data.get("momentum"),
                                "poc": pulse_data.get("poc"),
                                "ote": pulse_data.get("ote"),
                                "cvd_divergence": pulse_data.get("cvd_divergence")
                            }
                            existing_data = []
                            if os.path.exists(history_file):
                                with open(history_file, "r") as f:
                                    try: existing_data = json.load(f)
                                    except: existing_data = []
                            existing_data.append(history_entry)
                            saved_history.append({**history_entry, "timestamp_ms": int(datetime.now(IST).timestamp() * 1000)})
                            with open(history_file, "w") as f:
                                json.dump(existing_data[-500:], f, indent=2)
                            print(f"  💾 [{tf_label}] Sniper Signal Saved")
                        except Exception as e:
                            print(f"  ⚠️ Error saving history: {e}")

            except Exception as e:
                print(f"  🚨 Heartbeat Error [{tf_min}min]: {e}")
                continue
        
        # 💓 SERVER & BROKER HEARTBEAT
        if int(time.time()) % 20 == 0:
            broadcast_to_ws({"type": "heartbeat", "ts": get_synced_time()})
            # 🔱 NEW: BROKER KEEP-ALIVE
            if ctrader_connected and client:
                hb = ProtoHeartbeatEvent()

                client.send(hb, responseTimeoutInSeconds=120).addErrback(lambda f: None)



    # 🔱 Phase 0: Hydrate History from Disk before starting Stream
    hydrate_tick_history()

    # 🔱 Phase 3: Start Infrastructure
    print("📡 Starting cTrader 'Tick Radio' stream...")
    client.startService()

    # Schedule periodic 60s Tick Radio Backup
    save_loop = task.LoopingCall(save_tick_history)
    save_loop.start(60.0, now=False) 
    
    # Schedule 1s Heartbeat for UI & Logic
    heartbeat_loop = task.LoopingCall(predict_heartbeat)
    heartbeat_loop.start(1.0)
    
    # 🔱 Phase 3: Check for stale streams every 1s
    def check_for_stale_streams():
        now = time.time()
        for symbol in TARGET_SYMBOLS:
            # If authorized but no ticks for 30s (increased for Mac/Twisted stability)
            if ctrader_connected and last_tick_time.get(symbol, 0) < now - 30:
                if last_resubscribe_time.get(symbol, 0) < now - 60:
                    last_resubscribe_time[symbol] = now
                    try:
                        sym_id = SYMBOL_NAME_TO_ID.get(symbol)
                        if sym_id:
                            sub_req = ProtoOASubscribeSpotsReq(ctidTraderAccountId=active_account_id, symbolId=[sym_id])
                            client.send(sub_req, responseTimeoutInSeconds=60).addErrback(lambda f: None)
                    except: pass

    watchdog_loop = task.LoopingCall(check_for_stale_streams)
    watchdog_loop.start(1.0)
    
    twisted_reactor.run(installSignalHandlers=False)

# ══════════════════════════════════════════════════════════
# 🌐 FASTAPI + WEBSOCKET SERVER
# ══════════════════════════════════════════════════════════

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── REST Endpoints (backward compatible) ─────────────────

@app.get("/status")
# ── 💓 PERIODIC HEARTBEAT (Guaranteed Verdict Engine - Async v6.8) ──
async def heartbeat_worker_loop():
    """ 
    Unified background task that ensures snapshots are never missed 
    and the UI pulse (timer) remains active. 
    Running within the main FastAPI loop for thread-safety.
    """
    last_json_save = 0
    print("  💓 Heartbeat Worker Started (Unified Loop)...")
    while True:
        try:
            # 🔱 Global declarations MUST be at top of each iteration to satisfy Python scoping
            global last_market_tick_time, active_account_id, ctrader_connected

            now_ts = get_synced_time()
            dt_now = datetime.fromtimestamp(now_ts / 1000.0)
            cur_min = dt_now.minute
            cur_sec = dt_now.second
            
            output_state = {}
            
            # Check for boundary windows for each symbol
            for symbol in ["EURUSD", "GBPUSD"]:
                elapsed_3m = (cur_min % 3) * 60 + cur_sec
                elapsed_5m = (cur_min % 5) * 60 + cur_sec
                
                # 🦾 1. PHYSICS CALCULATION (Master Brain - Every 0.5s)
                # We run this always now to keep 'Process labels' moving
                update_wall_status_logic(symbol, now_ts, cur_sec, elapsed_3m, elapsed_5m)
                
                # 📡 2. ALWAYS-ON BROADCAST (Keeps UI Timer Alive)
                with state_lock:
                    l2 = live_l2_cache.get(symbol, {})
                    if l2:
                        wall_data = l2.get("wall", {})
                        # 🔱 TRIPLE ENGINE BROADCAST (v7.0)
                        if symbol == "EURUSD":
                            w_size = wall_data.get("size", "NONE")
                            
                            # Calculate walls per TF based on Visibility Engine v7.2 logic
                            tf_walls = {}
                            victory_payload = wall_data.get("victory_data")
                            
                            for tf in ["1min", "3min", "5min"]:
                                if "1min" in wall_data: # Proper decoupled dict
                                    tf_walls[tf] = wall_data.get(tf, {"type": "NONE", "size": "SCANNING", "intensity": 0})
                                    # Attach victory_data for compatibility with updateWall hook
                                    if victory_payload:
                                        tf_walls[tf]["victory_data"] = victory_payload
                                else:
                                    tf_walls[tf] = wall_data # Fallback for flat dictionary

                            # Calculate age of last tick for UI vitality
                            tick_age_s = round(time.time() - last_market_tick_time, 1)

                            broadcast_to_ws({
                                "type": "tick", # Match App.jsx
                                "symbol": symbol,
                                "ts": get_ist_time(),
                                "server_ts": now_ts,
                                "heartbeat": True,
                                "tick_age": tick_age_s,
                                "victory_data": victory_payload, # Global HUD data
                                # 🦅 TRIPLE ENGINE: Explicit multi-TF data
                                "timeframes": {
                                    "1min": {"time_left_ms": ((math.floor(now_ts / 60000) + 1) * 60000) - now_ts, "wall": tf_walls["1min"]},
                                    "3min": {"time_left_ms": ((math.floor(now_ts / 180000) + 1) * 180000) - now_ts, "wall": tf_walls["3min"]},
                                    "5min": {"time_left_ms": ((math.floor(now_ts / 300000) + 1) * 300000) - now_ts, "wall": tf_walls["5min"]}
                                },
                                "wall": tf_walls["1min"]
                            })
                        
                        # Prepare for JSON save
                        output_state[symbol] = {
                            "ticks": list(tick_history[symbol]),
                            "last_wall": wall_data,
                            "ts": now_ts
                        }

            # 🛡️ 4. BRIDGE VITALITY MONITOR (Self-Healing v6.9)
            # If EURUSD ticks have stopped for > 45s, the bridge is likely stuck
            tick_age = time.time() - last_market_tick_time
            if tick_age > 45 and ctrader_connected and active_account_id:
                print(f"  ⚠️ [VITALITY ALERT] Radio Bridge is silent ({tick_age:.0f}s). Triggering Resync...")
                # Attempt to refresh the main subscription to wake up the stream
                if SYMBOL_NAME_TO_ID.get("EURUSD"):
                    resync_req = ProtoOASubscribeSpotsReq()
                    resync_req.ctidTraderAccountId = active_account_id
                    resync_req.symbolId.append(SYMBOL_NAME_TO_ID["EURUSD"])
                    # Use callFromThread to safely interact with Twisted from the FastAPI loop
                    twisted_reactor.callFromThread(client.send, resync_req, responseTimeoutInSeconds=30)
                    last_market_tick_time = time.time() # Reset to prevent spamming
            
            # 💾 3. FAST JSON SAVE (Radio Style - Every 0.1s)
            if time.time() - last_json_save >= 0.1:
                try:
                    with open("live_ticks.json", "w") as f:
                        json.dump(output_state, f)
                    last_json_save = time.time()
                except Exception: pass

            await asyncio.sleep(0.5)
        except Exception as e:
            print(f"  ⚠️ Heartbeat Worker Error: {e}")
            await asyncio.sleep(1)

async def status():
    return {
        "server": "unified",
        "ctrader": ctrader_connected,
        "symbols": list(SYMBOLS.values()),
        "neural_v391": model_v391 is not None,
        "ws_clients": len(ws_clients),
    }


@app.get("/candles/{symbol}/{timeframe}")
async def get_candles(symbol: str, timeframe: str):
    sym = symbol.upper()
    if sym not in SYMBOLS.values():
        return JSONResponse(status_code=404, content={"message": f"Unknown symbol: {sym}"})

    data = get_full_candles(sym, timeframe.lower())
    if not data:
        # Fallback to JSON file
        filename = f"candles_{symbol.lower()}_{timeframe.lower()}.json"
        if os.path.exists(filename):
            with open(filename, "r") as f:
                return json.load(f)
        return JSONResponse(status_code=404, content={"message": "No data yet"})

    return data


@app.get("/neural/pulse")
async def get_pulse():
    return neural_pulse


# 🧠 AI SENSEI NARRATIVE WORKER (NVIDIA HYBRID)
async def narrative_worker_loop():
    """Background loop that fetches institutional narrative every 20s."""
    print("  🤖 AI Sensei Narrative Worker Started (NVIDIA)...")
    while True:
        try:
            symbol = "EURUSD"
            price = last_price.get(symbol, 0.0)
            poc = daily_poc.get(symbol, 0.0)
            l2 = live_l2_cache.get(symbol, {}).get("imbalance", 0.0)
            momentum = neural_pulse.get("mtf_momentum", 0.0)

            if price == 0:
                await asyncio.sleep(5)
                continue

            prompt = (
                f"Analyze EURUSD market context for an institutional trader:\n"
                f"- Price: {price}\n"
                f"- Daily POC: {poc}\n"
                f"- L2 Flow Imbalance: {l2}\n"
                f"- 1m Micro-Momentum: {momentum}\n\n"
                f"Briefly explain if this is a Retail Trap or Institutional Move. Max 25 words. "
                f"Talk like a professional hedge fund mentor."
            )

            try:
                # Primary: NVIDIA
                completion = nvidia_client.chat.completions.create(
                    model="meta/llama-3.1-70b-instruct",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.5,
                    max_tokens=64
                )
                narrative = completion.choices[0].message.content.strip()
            except Exception as e_nv:
                print(f"  ⚠️ NVIDIA Narrative Error: {e_nv}. Falling back to Groq...")
                # Fallback: Groq
                completion = groq_client.chat.completions.create(
                    model="llama-3.3-70b-versatile",
                    messages=[{"role": "user", "content": prompt}],
                    max_tokens=64
                )
                narrative = completion.choices[0].message.content.strip()
            
            # Remove quotes if AI added them
            narrative = narrative.replace('"', '').replace('"', '')
            neural_pulse["ai_narrative"] = narrative
            print(f"  🤖 AI SENSEI: {narrative[:50]}...")

        except Exception as e:
            print(f"  ⚠️ Narrative Worker Error: {e}")
        
        await asyncio.sleep(20) # 20 second refresh as planned



# ── WebSocket Endpoint ───────────────────────────────────

@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    loop = asyncio.get_event_loop()
    client_info = (loop, ws)
    ws_clients.add(client_info)
    print(f"  🔗 WebSocket client connected (total: {len(ws_clients)})")

    try:
        while True:
            # Listen for requests from client
            raw = await ws.receive_text()
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue

            if msg.get("type") == "subscribe":
                # Client wants history for a symbol/tf
                symbol = msg.get("symbol", "EURUSD").upper()
                tf = msg.get("tf", "3min").lower()
                candles = get_full_candles(symbol, tf)

                await ws.send_text(json.dumps({
                    "type": "history",
                    "symbol": symbol,
                    "tf": tf,
                    "candles": candles,
                }))

                # Also send current per-TF pulses
                await ws.send_text(json.dumps({
                    "type": "tick_raw",
                    "symbol": symbol,
                    "pulses": {tf_k: dict(neural_pulses.get(tf_k, {})) for tf_k in ["1min", "3min", "5min"]},
                }))
                
                # 📜 Send Prediction History Feed (The "Vault")
                await ws.send_text(json.dumps({
                    "type": "signal_history",
                    "symbol": symbol,
                    "history": saved_history # Sends last 500 signals with result, wall, fvg data
                }))

            elif msg.get("type") == "ping":
                await ws.send_text(json.dumps({"type": "pong"}))

    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"  ⚠️  WS error: {e}")
    finally:
        ws_clients.discard(client_info)
        print(f"  🔗 WebSocket client disconnected (total: {len(ws_clients)})")


# ══════════════════════════════════════════════════════════
# 🚀 MAIN
# ══════════════════════════════════════════════════════════

if __name__ == "__main__":
    # 🔱 Phase 0: Data & Model Hydration
    load_models() # Deprecated NO-OP
    hydrate_candle_history()
    hydrate_tick_history()
    
    # 🔱 Phase 1: Institutional Data Feed (SSI) - DISABLED FOR STABILITY
    # threading.Thread(target=fetch_sentiment, daemon=True).start()

    
    # 🔱 Phase 2: FastAPI + Narrative Engine (Threaded)
    print(f"\n{'═' * 55}")
    print(f"  🚀 UNIFIED CTRADER LIVE SERVER")
    print(f"  📊 REST API:   http://localhost:{SERVER_PORT}")
    print(f"  🔌 WebSocket:  ws://localhost:{SERVER_PORT}/ws")
    print(f"  📡 Status:     http://localhost:{SERVER_PORT}/status")
    print(f"{'═' * 55}\n")
    
    config = uvicorn.Config(app, host="0.0.0.0", port=SERVER_PORT, log_level="warning", loop="asyncio")
    server = uvicorn.Server(config)
    def run_fastapi():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        # loop.create_task(narrative_worker_loop()) # 🔱 Disabled to remove NVIDIA/Groq clutter
        loop.create_task(heartbeat_worker_loop()) # 🔱 V6.8: Native background pulse
        loop.run_until_complete(server.serve())
        
    t = threading.Thread(target=run_fastapi, daemon=True)
    t.start()
    
    # 🔱 Phase 3: cTrader 'Tick Radio' (Main Thread - Twisted)
    print("🚀 Starting Sniper Unified Server (Main Stream)...")
    try:
        start_ctrader_thread()
    except KeyboardInterrupt:
        print("🛑 Server manually stopped.")
    except Exception as e:
        print(f"❌ Critical Infrastructure Failure: {e}")
        traceback.print_exc()
