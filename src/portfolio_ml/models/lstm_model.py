"""Stacked 2-layer LSTM forecaster for 30-day forward returns.

Consumes sequences of PCA-reduced market-state vectors (one vector per
trading day) and predicts a target ticker's forward return over the
prediction horizon. Architecture: two stacked LSTM layers followed by a
linear head, matching the "stacked 2-layer LSTM" forecasting model studied
alongside Multiple Linear Regression in the original work.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class StackedLSTMForecaster(nn.Module):
    """2-layer stacked LSTM -> dropout -> linear regression head."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, input_size)
        out, _ = self.lstm(x)
        last_hidden = out[:, -1, :]  # final time-step representation
        return self.head(last_hidden).squeeze(-1)


def make_sequences(
    features: np.ndarray, labels: np.ndarray, seq_len: int
) -> tuple[np.ndarray, np.ndarray]:
    """Slide a fixed-length window over (time x n_features) features/labels."""
    n = features.shape[0]
    if n <= seq_len:
        raise ValueError(f"Need more than seq_len={seq_len} rows, got {n}.")
    X_seq = np.stack([features[i : i + seq_len] for i in range(n - seq_len)])
    y_seq = labels[seq_len:]
    return X_seq, y_seq


@dataclass
class TrainConfig:
    seq_len: int = 20
    hidden_size: int = 64
    num_layers: int = 2
    dropout: float = 0.2
    lr: float = 1e-3
    weight_decay: float = 1e-5
    batch_size: int = 64
    epochs: int = 30
    patience: int = 5
    seed: int = 0


def train_lstm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    config: TrainConfig = TrainConfig(),
    device: str | None = None,
) -> tuple[StackedLSTMForecaster, dict]:
    """Train the stacked LSTM with early stopping on validation MSE.

    ``X_*`` are (time x n_features) arrays; sequences are built internally.
    """
    torch.manual_seed(config.seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    Xtr_seq, ytr_seq = make_sequences(X_train, y_train, config.seq_len)
    Xval_seq, yval_seq = make_sequences(X_val, y_val, config.seq_len)

    train_ds = TensorDataset(
        torch.tensor(Xtr_seq, dtype=torch.float32), torch.tensor(ytr_seq, dtype=torch.float32)
    )
    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True)

    Xval_t = torch.tensor(Xval_seq, dtype=torch.float32, device=device)
    yval_t = torch.tensor(yval_seq, dtype=torch.float32, device=device)

    model = StackedLSTMForecaster(
        input_size=X_train.shape[1],
        hidden_size=config.hidden_size,
        num_layers=config.num_layers,
        dropout=config.dropout,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    loss_fn = nn.MSELoss()

    best_val = float("inf")
    best_state = None
    epochs_since_improve = 0
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(config.epochs):
        model.train()
        epoch_loss = 0.0
        n_batches = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1

        model.eval()
        with torch.no_grad():
            val_pred = model(Xval_t)
            val_loss = loss_fn(val_pred, yval_t).item()

        history["train_loss"].append(epoch_loss / max(n_batches, 1))
        history["val_loss"].append(val_loss)

        if val_loss < best_val - 1e-8:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_since_improve = 0
        else:
            epochs_since_improve += 1
            if epochs_since_improve >= config.patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    history["best_val_loss"] = best_val
    return model, history


def predict_lstm(
    model: StackedLSTMForecaster, X: np.ndarray, seq_len: int, device: str | None = None
) -> np.ndarray:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()
    n = X.shape[0]
    if n <= seq_len:
        raise ValueError(f"Need more than seq_len={seq_len} rows, got {n}.")
    X_seq = np.stack([X[i : i + seq_len] for i in range(n - seq_len)])
    with torch.no_grad():
        preds = model(torch.tensor(X_seq, dtype=torch.float32, device=device))
    return preds.cpu().numpy()
