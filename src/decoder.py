import torch.nn as nn
from src.attention import MultiHeadAttention
from src.encoder import FeedForward


class DecoderLayer(nn.Module):
    """Self-attention (causale) → Add & Norm → Cross-attention → Add & Norm → FFN.

    - *causal_mask* empêche le décodeur de voir le futur.
    - *padding_mask* masque les tokens [PAD] de l'encodeur.
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, n_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(
        self,
        x,
        encoder_output,
        causal_mask=None,
        padding_mask=None,
        return_attention=False,
    ):
        self_attn_out, self_attn_w = self.self_attn(
            x, x, x, causal_mask, return_attention=return_attention
        )
        x = self.norm1(x + self.dropout1(self_attn_out))

        cross_out, cross_attn_w = self.cross_attn(
            x,
            encoder_output,
            encoder_output,
            padding_mask,
            return_attention=return_attention,
        )
        x = self.norm2(x + self.dropout2(cross_out))

        ffn_out = self.ffn(x)
        x = self.norm3(x + self.dropout3(ffn_out))

        if return_attention:
            return x, self_attn_w, cross_attn_w
        return x


class Decoder(nn.Module):
    """Pile de *n_layers* ``DecoderLayer``."""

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
            [DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )

    def forward(
        self,
        x,
        encoder_output,
        causal_mask=None,
        padding_mask=None,
        return_attention=False,
    ):
        self_attentions = []
        cross_attentions = []
        for layer in self.layers:
            if return_attention:
                x, self_w, cross_w = layer(
                    x,
                    encoder_output,
                    causal_mask,
                    padding_mask,
                    return_attention=True,
                )
                self_attentions.append(self_w)
                cross_attentions.append(cross_w)
            else:
                x = layer(x, encoder_output, causal_mask, padding_mask)
        if return_attention:
            return x, self_attentions, cross_attentions
        return x