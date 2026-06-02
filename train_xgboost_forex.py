import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import os

# ==========================================
# 🧠 INSTITUTIONAL XGBOOST TRAINING ENGINE 🧠
# Optimized for 54,000+ Rows of EUR/USD 5min Data
# ==========================================

def train_forex_ai():
    # 1. LOAD DATA
    file_path = "TwelveData_EUR_USD_5min_Institutional.csv"
    if not os.path.exists(file_path):
        print(f"❌ ERROR: {file_path} not found! Run the downloader first.")
        return

    print(f"📥 Loading Institutional Dataset: {file_path}")
    df = pd.read_csv(file_path)
    print(f"📊 Dataset Size: {len(df):,} Rows | {len(df.columns)} Features")

    # 2. FEATURE SELECTION (X)
    # Removing columns that are not features (like datetime and raw OHLC) or targets
    drop_cols = ['datetime', 'open', 'high', 'low', 'close', 'ACTUAL_NEXT_UP', 'ACTUAL_NEXT_RANGE']
    # Check if they exist before dropping
    drop_cols = [c for c in drop_cols if c in df.columns]
    
    X = df.drop(columns=drop_cols)
    y = df['ACTUAL_NEXT_UP'] # 1 = Next Candle UP, 0 = Next Candle DOWN (Direction)

    # 3. SPLIT DATA (Training 80% | Testing 20%)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=False)

    # 4. XGBOOST HYPERPARAMETERS (QUANT NOIR OPTIMIZED)
    model = xgb.XGBClassifier(
        n_estimators=1000,
        max_depth=6,
        learning_rate=0.01,
        subsample=0.8,
        colsample_bytree=0.8,
        use_label_encoder=False,
        eval_metric='logloss',
        tree_method='hist', # Faster for 50k+ rows
        early_stopping_rounds=50,
        random_state=42
    )

    # 5. TRAINING
    print(f"🔥 Training XGBoost Model on {len(X_train):,} Institutional Candles...")
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=100)

    # 6. EVALUATION
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    
    print(f"\n🏆 PERFORMANCE SUMMARY 🏆")
    print(f"📊 Next-Candle Accuracy: {acc*100:.2f}%")
    print(classification_report(y_test, y_pred))

    # 7. SAVE MASTER MODEL
    model_name = "forex_ai_master_model.json"
    model.save_model(model_name)
    print(f"📁 Master Model Saved: {model_name}")
    print(f"🚀 YOUR AI IS NOW A MASTER TRADER!")

if __name__ == "__main__":
    # Check if XGBoost is installed
    try:
        train_forex_ai()
    except ImportError:
        print("❌ ERROR: Please run 'pip install xgboost scikit-learn' first!")
