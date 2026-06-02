import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import os
import glob
import time

# ── 1. CONFIGURATION ─────────────────────────────────────────────────────────
BATCH_SIZE = 128
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Automatically find datasets
DATA_DIR = None
MODEL_PATH = None

print("🔍 Scanning /kaggle/input directory...")
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        # print(f"Found file: {os.path.join(dirname, filename)}") # Uncomment if needed
        if filename.startswith('EXAM_') and filename.endswith('_X.pt'):
            DATA_DIR = dirname
        if filename == 'quantum_sniper_v1.pth':
            MODEL_PATH = os.path.join(dirname, filename)

if not DATA_DIR or not MODEL_PATH:
    print("\n❌ Error: Could not find EXAM data or quantum_sniper_v1.pth")
    print(f"Current DATA_DIR: {DATA_DIR}")
    print(f"Current MODEL_PATH: {MODEL_PATH}")
    print("\nHere is exactly what is inside /kaggle/input:")
    os.system("ls -laR /kaggle/input")
    exit()

print(f"✅ Found Tensor Data at: {DATA_DIR}")
print(f"✅ Found Trained AI at: {MODEL_PATH}")
print(f"🚀 Using Device: {device}\n")

# ── 2. THE AI BRAIN (QuantumSniperNet) ────────────────────────────────────
class QuantumSniperNet(nn.Module):
    def __init__(self, num_features=8, hidden_size=64):
        super(QuantumSniperNet, self).__init__()
        self.conv1 = nn.Conv1d(in_channels=num_features, out_channels=32, kernel_size=5, padding=2)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(kernel_size=2)
        self.lstm = nn.LSTM(input_size=32, hidden_size=hidden_size, num_layers=2, batch_first=True, dropout=0.2)
        self.fc1 = nn.Linear(hidden_size, 32)
        self.fc2 = nn.Linear(32, 9) # 9 Targets (1M HLC, 3M HLC, 5M HLC)
        
    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)
        x = x.transpose(1, 2)
        lstm_out, _ = self.lstm(x)
        last_time_step = lstm_out[:, -1, :]
        out = self.relu(self.fc1(last_time_step))
        out = self.fc2(out)
        return out

# ── 3. EVALUATION LOOP ────────────────────────────────────────────────────
def evaluate_model():
    # Load Model
    model = QuantumSniperNet(num_features=8).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()
    
    exam_files = sorted(glob.glob(os.path.join(DATA_DIR, "EXAM_*_X.pt")))
    
    if not exam_files:
        print("⚠️ No EXAM files found to test.")
        return

    print("🎓 INITIATING FINAL EXAM (Unseen Data Simulation)...")
    
    # Tracking variables for Win Rate
    # Indices in target: 2 = 1M Close, 5 = 3M Close, 8 = 5M Close
    total_trades = 0
    wins_1m = 0
    wins_3m = 0
    wins_5m = 0

    with torch.no_grad():
        for x_file in exam_files:
            y_file = x_file.replace("_X.pt", "_Y.pt")
            
            print(f"  Simulating trading on {os.path.basename(x_file)}...")
            X_tensor = torch.load(x_file).float()
            Y_tensor = torch.load(y_file).float()
            
            exam_dataset = TensorDataset(X_tensor, Y_tensor)
            exam_loader = DataLoader(exam_dataset, batch_size=BATCH_SIZE, shuffle=False)
            
            for batch_X, batch_Y in exam_loader:
                batch_X, batch_Y = batch_X.to(device), batch_Y.to(device)
                outputs = model(batch_X)
                
                # Check 1M Trades (Index 2)
                pred_1m = outputs[:, 2]
                actual_1m = batch_Y[:, 2]
                # Win if signs match (Both Positive=Buy Won, Both Negative=Sell Won)
                # Ignore trades where actual move was exactly 0 pips
                valid_mask_1m = actual_1m != 0
                wins_1m += (torch.sign(pred_1m[valid_mask_1m]) == torch.sign(actual_1m[valid_mask_1m])).sum().item()
                
                # Check 3M Trades (Index 5)
                pred_3m = outputs[:, 5]
                actual_3m = batch_Y[:, 5]
                valid_mask_3m = actual_3m != 0
                wins_3m += (torch.sign(pred_3m[valid_mask_3m]) == torch.sign(actual_3m[valid_mask_3m])).sum().item()
                
                # Check 5M Trades (Index 8)
                pred_5m = outputs[:, 8]
                actual_5m = batch_Y[:, 8]
                valid_mask_5m = actual_5m != 0
                wins_5m += (torch.sign(pred_5m[valid_mask_5m]) == torch.sign(actual_5m[valid_mask_5m])).sum().item()
                
                total_trades += batch_Y.size(0)
            
            # Free memory
            del X_tensor; del Y_tensor; del exam_dataset; del exam_loader

    # Calculate final percentages
    win_rate_1m = (wins_1m / total_trades) * 100
    win_rate_3m = (wins_3m / total_trades) * 100
    win_rate_5m = (wins_5m / total_trades) * 100
    
    print("\n=======================================================")
    print("📈 INSTITUTIONAL BACKTEST RESULTS (UNSEEN DATA)")
    print("=======================================================")
    print(f"Total Simulated Trades: {total_trades:,}")
    print("-------------------------------------------------------")
    print(f"🥇 1-Minute Horizon Win Rate: {win_rate_1m:.2f}%")
    print(f"🥈 3-Minute Horizon Win Rate: {win_rate_3m:.2f}%")
    print(f"🥉 5-Minute Horizon Win Rate: {win_rate_5m:.2f}%")
    print("=======================================================\n")
    
    if max(win_rate_1m, win_rate_3m, win_rate_5m) > 55.0:
        print("✅ PROFITABLE EDGE DETECTED! Model is ready for cTrader.")
    else:
        print("❌ WIN RATE TOO LOW. Model is not profitable yet. Needs more epochs or features.")

if __name__ == "__main__":
    evaluate_model()
