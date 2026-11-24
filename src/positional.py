import math
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Injecte l'information de position dans les embeddings.

    Deux modes :
    - "learned"    : `nn.Parameter` appris pendant l'entraînement.
    - "sinusoidal" : sinus/cosinus fixes (Vaswani et al. 2017).
    """

    def __init__(self, d_model: int, max_len: int, method: str = "learned"):
        super().__init__()
        self.d_model = d_model
        self.method = method

        if method == "learned":
            self.weight = nn.Parameter(torch.randn(1, max_len, d_model))
        elif method == "sinusoidal":
            pe = torch.zeros(1, max_len, d_model)
            position = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
            div_term = torch.exp(
                torch.arange(0, d_model, 2, dtype=torch.float)
                * (-math.log(10000.0) / d_model)
            )
            pe[0, :, 0::2] = torch.sin(position * div_term)
            pe[0, :, 1::2] = torch.cos(position * div_term)
            self.register_buffer("pe", pe)
        else:
            raise ValueError(f"Unknown method: {method}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        if self.method == "learned":
            return x + self.weight[:, :seq_len, :]
        return x + self.pe[:, :seq_len, :]