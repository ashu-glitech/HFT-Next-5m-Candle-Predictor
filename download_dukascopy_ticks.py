"""
Dukascopy Tick Data Downloader
Downloads EUR/USD tick data (2 years) for Transformer training.
Saves as: DUKA_TICKS_EURUSD.csv
"""

import struct
import lzma
import requests
import pandas as pd
from datetime import datetime, timedelta
import time
import os

# CONFIG
SYMBOL = "EURUSD"
START_DATE = datetime(2023, 1, 1)
END_DATE   = datetime(2025, 1, 1)
OUTPUT_FILE = "DUKA_TICKS_EURUSD.csv"

DUKA_URL = "https://datafeed.dukascopy.com/datafeed/{symbol}/{year}/{month:02d}/{day:02d}/{hour:02d}h_ticks.bi5"

def download_hour(symbol, dt):
    """Download one hour of tick data from Dukascopy."""
    url = DUKA_URL.format(
        symbol=symbol,
        year=dt.year,
        month=dt.month - 1,  # Dukascopy months are 0-indexed
        day=dt.day,
        hour=dt.hour
    )
    try:
        r = requests.get(url, timeout=10)
        if r.status_code == 200 and len(r.content) > 0:
            raw = lzma.decompress(r.content)
            ticks = []
            record_size = 20
            for i in range(0, len(raw), record_size):
                chunk = raw[i:i+record_size]
                if len(chunk) < record_size:
                    break
                ms, ask, bid, ask_vol, bid_vol = struct.unpack(">IIIff", chunk)
                ts = dt + timedelta(milliseconds=ms)
                ticks.append({
                    "datetime": ts,
                    "ask": round(ask / 100000.0, 5),
                    "bid": round(bid / 100000.0, 5),
                    "mid": round((ask + bid) / 200000.0, 5),
                    "ask_vol": round(ask_vol, 2),
                    "bid_vol": round(bid_vol, 2)
                })
            return ticks
    except lzma.LZMAError:
        pass  # Empty hour
    except Exception as e:
        pass
    return []

def download_all():
    all_ticks = []
    current = START_DATE
    total_hours = int((END_DATE - START_DATE).total_seconds() / 3600)
    done = 0
    
    print(f"Downloading {SYMBOL} tick data: {START_DATE.date()} to {END_DATE.date()}")
    print(f"Total hours to process: {total_hours:,}")
    print("-" * 50)
    
    while current < END_DATE:
        ticks = download_hour(SYMBOL, current)
        all_ticks.extend(ticks)
        done += 1
        
        if done % 100 == 0:
            pct = done / total_hours * 100
            print(f"Progress: {pct:.1f}% | Ticks collected: {len(all_ticks):,} | Current: {current.strftime('%Y-%m-%d %H:00')}")
            
            # Save checkpoint every 500 hours
            if done % 500 == 0 and all_ticks:
                df = pd.DataFrame(all_ticks)
                df.to_csv(OUTPUT_FILE, index=False)
                print(f"  [Checkpoint saved: {len(df):,} rows]")
        
        current += timedelta(hours=1)
        time.sleep(0.05)  # Polite delay
    
    if all_ticks:
        df = pd.DataFrame(all_ticks)
        df.to_csv(OUTPUT_FILE, index=False)
        print(f"\nDONE! Total ticks: {len(df):,}")
        print(f"File saved: {OUTPUT_FILE}")
        print(f"File size: {os.path.getsize(OUTPUT_FILE) / 1024 / 1024:.1f} MB")
    else:
        print("No ticks downloaded. Check internet connection.")

if __name__ == "__main__":
    download_all()
