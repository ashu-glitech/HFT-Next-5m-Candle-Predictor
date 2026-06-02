import torch
import torch.nn as nn
import numpy as np
import math

# ==========================================
# 🧠 ARCHITECTURE 1: BRAIN V1 (Classification)
# ==========================================
class TradingTransformerV1(nn.Module):
    def __init__(self, input_dim=1, d_model=64, nhead=4, num_layers=3, dropout=0.1):
        super().__init__()
        self.input_mapping = nn.Linear(input_dim, d_model)
        encoder_layers = nn.TransformerEncoderLayer(d_model, nhead, d_model*2, dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers)
        self.output_layer = nn.Linear(d_model, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = x.unsqueeze(-1)
        x = self.input_mapping(x)
        output = self.transformer_encoder(x)
        return self.sigmoid(self.output_layer(output[:, -1, :]))

# ==========================================
# 🚀 ARCHITECTURE 2: V2 PIPS (Regression)
# ==========================================
class PipsTransformerV2(nn.Module):
    def __init__(self, d_model=128, nhead=8, layers=4):
        super().__init__()
        self.map = nn.Linear(1, d_model)
        layer = nn.TransformerEncoderLayer(d_model, nhead, d_model*4, batch_first=True)
        self.tf = nn.TransformerEncoder(layer, layers)
        self.out = nn.Linear(d_model, 1)

    def forward(self, x):
        x = self.map(x.unsqueeze(-1))
        x = self.tf(x)
        return self.out(x[:, -1, :])

def run_diagnostic():
    DEVICE = torch.device("cpu")
    print("🔍 --- NEURAL BRAIN DIAGNOSTIC START ---")

    # 1. Test Brain V1
    try:
        model_v1 = TradingTransformerV1()
        model_v1.load_state_dict(torch.load("neural_forex_brain.pth", map_location=DEVICE))
        model_v1.eval()
        print("✅ Brain V1 (Directional) Loaded.")
    except Exception as e:
        print(f"❌ V1 Error: {e}")

    # 2. Test V2 Pips
    try:
        model_v2 = PipsTransformerV2()
        model_v2.load_state_dict(torch.load("neural_forex_v2_pips.pth", map_location=DEVICE))
        model_v2.eval()
        print("✅ V2 Pips (Size) Loaded.")
    except Exception as e:
        print(f"❌ V2 Error: {e}")

    # 3. Create Dummy Sequence (60 ticks)
    # Simulate a slight uptrend
    dummy_data = np.linspace(1.08500, 1.08560, 60).astype(np.float32)
    input_tensor = torch.from_numpy(dummy_data).unsqueeze(0)

    print("\n📈 Prediction on Sample Data (Last 60 ticks):")
    
    with torch.no_grad():
        # V1 Prediction
        prob_v1 = model_v1(input_tensor).item()
        direction = "🟢 UP" if prob_v1 > 0.5 else "🔴 DOWN"
        print(f"  ∟ [V1 Direction]: {direction} (Confidence: {prob_v1*100:.2f}%)")

        # V2 Prediction
        pips_v2 = model_v2(input_tensor).item()
        print(f"  ∟ [V2 Intensity]: {pips_v2:.4f} Pips Move Expected")

    print("\n🎯 Result: V1 focuses on WIN RATE, V2 focuses on PROFIT SIZE.")

if __name__ == "__main__":
    run_diagnostic()
