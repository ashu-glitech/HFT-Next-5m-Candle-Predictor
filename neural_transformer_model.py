import torch
import torch.nn as nn
import math

# ==========================================================
# 🧠 INSTITUTIONAL NEURAL TRANSFORMER (Trading GPT)
# This is the 'Brain' optimized for Kaggle T4 GPUs.
# ==========================================================

class TradingTransformer(nn.Module):
    def __init__(self, input_dim=1, d_model=64, nhead=4, num_layers=3, dropout=0.1):
        super(TradingTransformer, self).__init__()
        self.model_type = 'Transformer'
        
        # Mapping input features to the model dimension
        self.input_mapping = nn.Linear(input_dim, d_model)
        
        # Positional Encoding (Critical for sequence order)
        self.pos_encoder = PositionalEncoding(d_model, dropout)
        
        # Transformer Layers
        encoder_layers = nn.TransformerEncoderLayer(d_model, nhead, d_model*2, dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers)
        
        # Output Head (Predicts 0=RED, 1=GREEN)
        self.output_layer = nn.Linear(d_model, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x shape: (batch, seq_len) -> we need (batch, seq_len, 1)
        x = x.unsqueeze(-1)
        x = self.input_mapping(x)
        x = self.pos_encoder(x)
        output = self.transformer_encoder(x)
        
        # Take the last sequence element's output for prediction
        last_out = output[:, -1, :]
        return self.sigmoid(self.output_layer(last_out))

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)

# Example:
# model = TradingTransformer()
# print(f"Transformer Initialized with {sum(p.numel() for p in model.parameters()):,} parameters.")
