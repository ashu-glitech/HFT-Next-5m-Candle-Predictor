import pandas as pd
import numpy as np
import os

# ==========================================================
# 🧠 TICK-TO-SEQUENCE PROCESSOR (For Neural Pulse)
# This converts raw ticks into windows for the Transformer.
# ==========================================================

INPUT_FILE = "DUKA_TICKS_EURUSD.csv"
OUTPUT_FILE = "TRANSFORMER_WINDOWS_EURUSD.npy"
WINDOW_SIZE = 60  # Number of ticks per sequence (approx 1 min)

def process_ticks():
    if not os.path.exists(INPUT_FILE):
        print(f"❌ Error: {INPUT_FILE} not found. Wait for the download to finish!")
        return

    print(f"📊 Loading Raw Tick Data...")
    # Loading mid price only to save memory
    df = pd.read_csv(INPUT_FILE, usecols=['mid'])
    
    # Calculate percentage change (better for Neural Networks)
    print("📈 Calculating Returns...")
    df['returns'] = df['mid'].pct_change()
    data = df['returns'].dropna().values
    
    print(f"🏗️  Building {WINDOW_SIZE}-Tick Sequence Windows...")
    X, y = [], []
    
    # We use a sliding window
    for i in range(len(data) - WINDOW_SIZE):
        X.append(data[i:i+WINDOW_SIZE])
        y.append(1 if data[i+WINDOW_SIZE] > 0 else 0) # Next tick direction
        
        if i % 1_000_000 == 0:
            print(f"   ∟ Processed {i:,} / {len(data):,} ticks...")

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int8)
    
    print(f"📁 Saving to {OUTPUT_FILE} ({len(X):,} sequences)...")
    with open(OUTPUT_FILE, 'wb') as f:
        np.save(f, X)
        np.save(f, y)

    print("🚀 DONE! Transformer data is ready for training on Kaggle GPU!")

if __name__ == "__main__":
    process_ticks()
