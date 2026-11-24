import torch.nn as nn
from src.attention import MultiHeadAttention


class FeedForward(nn.Module):
    """MLP à 2 couches (ReLU) — appliqué position par position."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.linear2(self.dropout(self.relu(self.linear1(x))))


class EncoderLayer(nn.Module):
    """Self-attention → Add & Norm → FFN → Add & Norm."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, mask=None, return_attention=False):
        attn_out, attn_w = self.self_attn(
            x, x, x, mask, return_attention=return_attention
        )
        x = self.norm1(x + self.dropout1(attn_out))
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout2(ffn_out))
        if return_attention:
            return x, attn_w
        return x


class Encoder(nn.Module):
    """Pile de *n_layers* ``EncoderLayer`` avec propagation optionnelle
    des poids d'attention pour analyse."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        n_layers: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )

    def forward(self, x, mask=None, return_attention=False):
        attentions = []
        for layer in self.layers:
            if return_attention:
                x, attn_w = layer(x, mask, return_attention=True)
                attentions.append(attn_w)
            else:
                x = layer(x, mask, return_attention=False)
        if return_attention:
            return x, attentions
        return x