import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import os

def verify():
    model_path = "forex_ai_master_model.json"
    data_path = "BEAST_DATA_EUR_USD_1min.csv"
    
    if not os.path.exists(model_path):
        print("❌ Model not found.")
        return

    print("📊 Loading Master Model...")
    model = xgb.XGBClassifier()
    model.load_model(model_path)
    
    print("📈 Extracting Validation Slice (20% of 800k rows)...")
    df = pd.read_csv(data_path)
    df['datetime'] = pd.to_datetime(df['datetime'])
    df.sort_values('datetime', ascending=True, inplace=True)
    df.set_index('datetime', inplace=True)
    
    # Simple feature engineering for 1min testing
    df['body_size'] = abs(df['close'] - df['open'])
    df['range'] = df['high'] - df['low']
    df['velocity'] = (df['body_size'] * 100000)
    df['tf_id'] = 1 
    df['is_green'] = (df['close'] > df['open']).astype(int)
    df['streak'] = df['is_green'].groupby((df['is_green'] != df['is_green'].shift()).cumsum()).cumcount() + 1
    df['ema200'] = df['close'].ewm(span=200, adjust=False).mean()
    df['dist_ema200'] = df['close'] - df['ema200']
    df['TARGET'] = (df['close'].shift(-1) > df['open'].shift(-1)).astype(int)
    df.dropna(inplace=True)

    drop_cols = ['open', 'high', 'low', 'close', 'TARGET']
    X = df.drop(columns=drop_cols)
    y = df['TARGET']
    
    # Test on the last 50,000 candles
    X_test = X.tail(50000)
    y_test = y.tail(50000)
    
    print(f"🏁 Predicting 50,000 Next-Candles...")
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    acc = accuracy_score(y_test, y_pred)
    
    print("\n" + "="*40)
    print(f"🔥 MASTER AI PERFORMANCE REPORT 🔥")
    print("="*40)
    print(f"Overall Accuracy: {acc*100:.2f}%")
    
    # Calculate "High Confidence" Accuracy
    high_conf_mask = (y_prob > 0.85) | (y_prob < 0.15)
    if high_conf_mask.any():
        hc_acc = accuracy_score(y_test[high_conf_mask], y_pred[high_conf_mask])
        print(f"BULL/BEAR EDGE (Confidence > 85%): {hc_acc*100:.2f}%")
    else:
        print("No High Confidence signals found in this slice.")
        
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    print("="*40)

if __name__ == "__main__":
    verify()
