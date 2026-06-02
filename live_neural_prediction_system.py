import torch
import torch.nn as nn
import requests
import json
import time
from collections import deque
import numpy as np

# ==========================================================
# 🛰️ LIVE NEURAL INFERENCE BRIDGE
# This script loads your Kaggle 'Brain' and predicts LIVE.
# ==========================================================

# ── CONFIG ──────────────────────────────────────────────────
MODEL_FILE = "neural_forex_brain.pth"
SYMBOL = "EUR/USD"
WINDOW_SIZE = 60 # Same as training
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ── THE BRAIN (Must match Kaggle architecture) ──────────────
class TradingTransformer(nn.Module):
    def __init__(self, d_model=64, nhead=4, layers=3):
        super().__init__()
        self.map = nn.Linear(1, d_model)
        self.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(d_model, nhead, d_model*4, batch_first=True), layers)
        self.out = nn.Linear(d_model, 1)
        self.sig = nn.Sigmoid()

    def forward(self, x):
        x = self.map(x.unsqueeze(-1))
        return self.sig(self.out(self.tf(x)[:, -1, :]))

# ── INITIALIZATION ──────────────────────────────────────────
print(f"🧠 Loading Neural Brain from {MODEL_FILE}...")
model = TradingTransformer().to(DEVICE)
try:
    if torch.cuda.is_available():
        model.load_state_dict(torch.load(MODEL_FILE))
    else:
        model.load_state_dict(torch.load(MODEL_FILE, map_location=torch.device('cpu')))
    model.eval()
    print("✅ Model loaded successfully!")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    print("Wait for Kaggle to finish training and download the .pth file first!")

# ── LIVE TICK STREAM ────────────────────────────────────────
tick_history = deque(maxlen=WINDOW_SIZE)

def predict_live(current_tick):
    tick_history.append(current_tick)
    
    if len(tick_history) < WINDOW_SIZE:
        print(f"   Building context... ({len(tick_history)}/{WINDOW_SIZE})", end="\r")
        return None
    
    # Convert to Tensor
    seq = np.array(tick_history, dtype=np.float32)
    seq = (seq - np.mean(seq)) / (np.std(seq) + 1e-8) # Standardize
    
    input_tensor = torch.from_numpy(seq).unsqueeze(0).to(DEVICE)
    
    with torch.no_grad():
        prob = model(input_tensor).item()
    
    return prob

# ── MOCK/LIVE WEBSOCKET BRIDGE ──────────────────────────────
def run_live_bridge(api_key):
    print(f"\n📡 Connecting to Live Market Stream ({SYMBOL})...")
    
    last_price = None
    while True:
        try:
            # Polling price from Twelve Data
            url = f"https://api.twelvedata.com/price?symbol={SYMBOL}&apikey={api_key}"
            response = requests.get(url, timeout=10)
            data = response.json()
            
            if 'price' in data:
                price = float(data['price'])
                if price != last_price:
                    prob = predict_live(price)
                    if prob is not None:
                        direction = "🟢 BULLFISH" if prob > 0.5 else "🔴 BEARISH"
                        confidence = prob if prob > 0.5 else (1 - prob)
                        print(f"[{time.strftime('%H:%M:%S')}] Price: {price:.5f} | Signal: {direction} | Logic: {confidence*100:.1f}% Match")
                        
                        # Export to Dashboard Bridge
                        with open("neural_pulse_latest.json", "w") as f_json:
                            json.dump({
                                "price": price,
                                "direction": "UP" if prob > 0.5 else "DOWN",
                                "probability": round(confidence * 100, 1),
                                "timestamp": time.strftime('%H:%M:%S')
                            }, f_json)
                    last_price = price
            
            time.sleep(1) 
        except Exception as e:
            print(f"Stream error: {e}")
            time.sleep(5)

if __name__ == "__main__":
    print("\n--- NEXT STEPS ---")
    print(f"1. Wait for Kaggle to finish and download '{MODEL_FILE}'.")
    print(f"2. Put '{MODEL_FILE}' in the folder: c:/Users/ashu/Downloads/forx/")
    print("3. Run the following command (replace YOUR_KEY):")
    print("   python live_neural_prediction_system.py")
    
    # Example execution (User will run this manually)
    # api_key = "YOUR_TWELVE_DATA_API_KEY"
    # run_live_bridge(api_key)
