"""Bidirectional LSTM + Temporal Attention model for ISL motion sign classification."""

from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn


class ISLMotionLSTM(nn.Module):
    """Sequence classifier for dynamic sign language keypoint trajectories."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
        )
        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        # Temporal attention weights focus on the active motion frames
        self.attention = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_size * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, input_dim)
        h = self.input_proj(x)
        lstm_out, _ = self.lstm(h)                       # (batch, seq_len, hidden*2)
        attn_scores = self.attention(lstm_out)           # (batch, seq_len, 1)
        attn_weights = torch.softmax(attn_scores, dim=1) # (batch, seq_len, 1)
        context = torch.sum(lstm_out * attn_weights, dim=1)
        return self.classifier(context)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def save_checkpoint(
    path: Path,
    model: ISLMotionLSTM,
    labels: List[str],
    meta: Dict,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "labels": labels,
            "meta": meta,
        },
        path,
    )


def load_checkpoint(path: Path, device: torch.device) -> Tuple[ISLMotionLSTM, List[str], Dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    meta = ckpt["meta"]
    labels = ckpt["labels"]
    model = ISLMotionLSTM(
        input_dim=meta["input_dim"],
        num_classes=len(labels),
        hidden_size=meta["hidden_size"],
        num_layers=meta["num_layers"],
        dropout=meta["dropout"],
    ).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, labels, meta
