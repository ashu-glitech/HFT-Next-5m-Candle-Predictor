"""
🌐 API SERVER V2 - ULTIMATE
═══════════════════════════════════════════════════════
Serves data for the React Dashboard. Reads from JSON files.
═══════════════════════════════════════════════════════
"""
import os
import json
import asyncio
import logging
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn

# 📊 LOGGING
logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger("APIServer")

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

def load_json(path, default=None):
    if os.path.exists(path):
        try:
            with open(path, "r") as f:
                return json.load(f)
        except Exception as e:
            logger.warning(f"Error reading {path}: {e}")
    return default or {}

@app.get("/status")
async def get_status():
    engine_online = os.path.exists("live_candles.json")
    return {
        "status": "online",
        "engine": "RUNNING" if engine_online else "OFFLINE",
        "timestamp": os.path.getmtime("live_candles.json") if engine_online else 0
    }

@app.get("/neural/pulse")
async def get_pulse():
    return load_json("neural_pulse_latest.json", {"direction": "NEUTRAL", "probability": 50, "pips": 0})

@app.get("/candles/{symbol}/{timeframe}")
async def get_candles(symbol: str, timeframe: str):
    sym = symbol.upper()
    candles = load_json("live_candles.json")
    # cTrader engine saves tf_min as keys, so map timeframe labels
    tf_map = {"3min": "3", "5min": "5"}
    tf_key = tf_map.get(timeframe.lower())
    
    symbol_data = candles.get(sym, {})
    candle = symbol_data.get(tf_key)
    
    if candle:
        return [candle] # Frontend expects an array
    return []

@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    logger.info("New UI client connected via WebSocket.")
    
    current_sub = {"symbol": None, "tf": None}
    last_pulse = None
    last_tick_time = 0

    async def send_history(symbol, timeframe):
        # candles_eurusd_3min.json
        filename = f"candles_{symbol.lower()}_{timeframe.lower()}.json"
        if os.path.exists(filename):
            try:
                with open(filename, "r") as f:
                    history = json.load(f)
                await ws.send_json({
                    "type": "history",
                    "symbol": symbol.upper(),
                    "tf": timeframe.lower(),
                    "candles": history
                })
                logger.info(f"Sent history for {symbol} {timeframe}")
            except Exception as e:
                logger.error(f"Error loading history: {e}")

    try:
        while True:
            # 1. Handle incoming messages (subscriptions)
            try:
                # Non-blocking wait for message
                data = await asyncio.wait_for(ws.receive_json(), timeout=0.1)
                if data.get("type") == "subscribe":
                    current_sub["symbol"] = data.get("symbol", "EURUSD").upper()
                    current_sub["tf"] = data.get("tf", "3min").lower()
                    logger.info(f"Client subscribed to {current_sub}")
                    await send_history(current_sub["symbol"], current_sub["tf"])
            except asyncio.TimeoutError:
                pass
            except Exception as e:
                # Disconnect or malformed JSON
                break

            # 2. Stream Neural Pulse
            pulse = load_json("neural_pulse_latest.json")
            if pulse != last_pulse:
                await ws.send_json({"type": "prediction", **pulse})
                last_pulse = pulse

            # 3. Stream Live Ticks (Candles)
            if current_sub["symbol"]:
                candles_data = load_json("live_candles.json")
                # Map tf to engine keys ("3", "5")
                tf_map = {"3min": "3", "5min": "5"}
                tf_key = tf_map.get(current_sub["tf"])
                
                symbol_candles = candles_data.get(current_sub["symbol"], {})
                candle = symbol_candles.get(tf_key)
                
                if candle:
                    # Only send if the candle has updated (price or time)
                    # App.jsx expects { type: 'tick', symbol, tf, price, candle: { time, open, high, low, close } }
                    await ws.send_json({
                        "type": "tick",
                        "symbol": current_sub["symbol"],
                        "tf": current_sub["tf"],
                        "price": candle["close"],
                        "candle": candle
                    })
            
            # 4. Status Update
            candles_meta = os.path.getmtime("live_candles.json") if os.path.exists("live_candles.json") else 0
            await ws.send_json({
                "type": "status",
                "engine": "RUNNING" if candles_meta > 0 else "OFFLINE",
                "last_update": candles_meta
            })
            
            await asyncio.sleep(0.1) 

    except WebSocketDisconnect:
        logger.info("UI client disconnected.")
    except Exception as e:
        logger.error(f"WS Error: {e}")
    finally:
        try:
            await ws.close()
        except:
            pass

if __name__ == "__main__":
    logger.info("🚀 API SERVER V2-Elite active on http://0.0.0.0:8002")
    uvicorn.run(app, host="0.0.0.0", port=8002)
