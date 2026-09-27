"""LSTM Autoencoder for anomaly detection.

This module provides a deep learning anomaly detection layer using an LSTM
Autoencoder. It learns normal temporal patterns from the 3 main parameters
(temp_c, rh_pct, pressure_hpa) and uses reconstruction error as the anomaly score.
"""

import os
import numpy as np
import pandas as pd

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class LSTMAutoencoder(nn.Module if TORCH_AVAILABLE else object):
    def __init__(self, input_dim=3, hidden_dim=64, latent_dim=16, seq_len=24):
        super().__init__()
        self.seq_len = seq_len
        self.input_dim = input_dim
        
        if not TORCH_AVAILABLE:
            return
            
        # Encoder
        self.enc_lstm1 = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.enc_lstm2 = nn.LSTM(hidden_dim, latent_dim, batch_first=True)
        
        # Decoder
        self.dec_lstm1 = nn.LSTM(latent_dim, hidden_dim, batch_first=True)
        self.dec_lstm2 = nn.LSTM(hidden_dim, input_dim, batch_first=True)
        
    def forward(self, x):
        # Encoder
        x, _ = self.enc_lstm1(x)
        x, (hidden, _) = self.enc_lstm2(x)
        
        # Latent representation is the last hidden state
        # Repeat it for the decoder to reconstruct the sequence
        latent = hidden[-1].unsqueeze(1).repeat(1, self.seq_len, 1)
        
        # Decoder
        x, _ = self.dec_lstm1(latent)
        x, _ = self.dec_lstm2(x)
        return x


def build_model(input_dim=3, hidden_dim=64, latent_dim=16, seq_len=24):
    """Creates the LSTM Autoencoder model."""
    if not TORCH_AVAILABLE:
        return None
    return LSTMAutoencoder(input_dim, hidden_dim, latent_dim, seq_len)


def _create_sequences(data, seq_len):
    """Creates sliding window sequences."""
    xs = []
    for i in range(len(data) - seq_len + 1):
        xs.append(data[i:i + seq_len])
    return np.array(xs)


def train_autoencoder(df, stations, epochs=50, seq_len=24, batch_size=64):
    """Trains the autoencoder on clean data from all stations."""
    if not TORCH_AVAILABLE:
        return None, None
        
    # We only train on the clean data (where flagged=False) if the column exists
    train_df = df
    if "flagged" in df.columns:
        train_df = df[~df["flagged"]]
    
    # Extract only the 3 main parameters
    cols = ["temp_c", "rh_pct", "pressure_hpa"]
    data = train_df[cols].to_numpy()
    
    # Simple min-max normalization per parameter
    d_min = np.nanmin(data, axis=0)
    d_max = np.nanmax(data, axis=0)
    # Avoid division by zero
    range_val = d_max - d_min
    range_val[range_val == 0] = 1.0
    
    normalized_data = (data - d_min) / range_val
    normalized_data = np.nan_to_num(normalized_data, nan=0.0)
    
    # Create sequences per station to avoid cross-station windows
    all_seqs = []
    for st in stations:
        st_data = normalized_data[train_df["station_id"] == st]
        if len(st_data) >= seq_len:
            seqs = _create_sequences(st_data, seq_len)
            all_seqs.append(seqs)
            
    if not all_seqs:
        return None, None
        
    X_train = np.vstack(all_seqs)
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    
    dataset = TensorDataset(X_train_t, X_train_t)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    model = build_model(input_dim=3, hidden_dim=64, latent_dim=16, seq_len=seq_len)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    
    model.train()
    for epoch in range(epochs):
        for batch_x, batch_y in dataloader:
            optimizer.zero_grad()
            output = model(batch_x)
            loss = criterion(output, batch_y)
            loss.backward()
            optimizer.step()
            
    # Store normalization parameters with the model
    bundle = {
        "model_state": model.state_dict(),
        "min": d_min,
        "max": d_max,
        "seq_len": seq_len
    }
    return model, bundle


def score_autoencoder(model_bundle, df, seq_len=24):
    """Returns per-reading anomaly scores using reconstruction error.
    
    Higher reconstruction error = more anomalous.
    """
    if not TORCH_AVAILABLE or model_bundle is None or len(df) == 0:
        return np.zeros(len(df))
        
    cols = ["temp_c", "rh_pct", "pressure_hpa"]
    data = df[cols].to_numpy()
    
    d_min = model_bundle["min"]
    d_max = model_bundle["max"]
    range_val = d_max - d_min
    range_val[range_val == 0] = 1.0
    
    normalized_data = (data - d_min) / range_val
    normalized_data = np.nan_to_num(normalized_data, nan=0.0)
    
    if len(normalized_data) < seq_len:
        return np.zeros(len(df))
        
    seqs = _create_sequences(normalized_data, seq_len)
    seqs_t = torch.tensor(seqs, dtype=torch.float32)
    
    model = build_model(seq_len=seq_len)
    model.load_state_dict(model_bundle["model_state"])
    model.eval()
    
    with torch.no_grad():
        reconstructed = model(seqs_t)
        
    # Calculate MSE per sequence
    mse = torch.mean((seqs_t - reconstructed) ** 2, dim=(1, 2)).numpy()
    
    # Pad the beginning to match df length
    # The first (seq_len - 1) items get the first window's score
    scores = np.zeros(len(df))
    pad_len = seq_len - 1
    scores[pad_len:] = mse
    scores[:pad_len] = mse[0] if len(mse) > 0 else 0
    
    return scores


def save_model(model_bundle, path):
    """Persists the model bundle."""
    if not TORCH_AVAILABLE or model_bundle is None:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(model_bundle, path)


def load_model(path):
    """Loads a persisted model bundle."""
    if not TORCH_AVAILABLE or not os.path.exists(path):
        return None
    return torch.load(path)
