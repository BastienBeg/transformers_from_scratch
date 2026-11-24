import torch
import torch.nn as nn
from src.encoder import Encoder
from src.decoder import Decoder
from src.positional import PositionalEncoding


class TransformerSeq2Seq(nn.Module):
    """Transformer Encoder-Decoder pour l'arithmétique.

    Pipeline : src → Embedding + Position → Encoder
               tgt → Embedding + Position → Decoder → Output projection → logits

    ``generate()`` décode pas à pas (autoregressif) avec arrêt sur [PAD].
    ``return_attention=True`` renvoie les poids pour analyse.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        n_heads: int,
        d_ff: int,
        n_encoder_layers: int,
        n_decoder_layers: int,
        dropout: float,
        max_seq_len: int,
        positional: str = "learned",
        pad_token_id: int = 0,
    ):
        super().__init__()
        self.pad_token_id = pad_token_id
        self.d_model = d_model

        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_token_id)
        self.pos_encoding = PositionalEncoding(d_model, max_seq_len, positional)
        self.encoder = Encoder(d_model, n_heads, d_ff, n_encoder_layers, dropout)
        self.decoder = Decoder(d_model, n_heads, d_ff, n_decoder_layers, dropout)
        self.output_proj = nn.Linear(d_model, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def _make_causal_mask(self, size: int, device: torch.device) -> torch.Tensor:
        return torch.tril(torch.ones(size, size, device=device)).view(1, 1, size, size)

    def _make_padding_mask(self, x: torch.Tensor) -> torch.Tensor | None:
        if self.pad_token_id < 0:
            return None
        mask = (x != self.pad_token_id).unsqueeze(1).unsqueeze(2)
        return mask.float()

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor,
        return_attention: bool = False,
    ):
        src_padding_mask = self._make_padding_mask(src)
        tgt_causal_mask = self._make_causal_mask(tgt.size(1), tgt.device)

        src_embedded = self.dropout(
            self.pos_encoding(self.embedding(src) * (self.d_model**0.5))
        )
        tgt_embedded = self.dropout(
            self.pos_encoding(self.embedding(tgt) * (self.d_model**0.5))
        )

        if return_attention:
            enc_out, enc_attn = self.encoder(
                src_embedded, src_padding_mask, return_attention=True
            )
            dec_out, dec_self_attn, dec_cross_attn = self.decoder(
                tgt_embedded,
                enc_out,
                tgt_causal_mask,
                src_padding_mask,
                return_attention=True,
            )
        else:
            enc_out = self.encoder(src_embedded, src_padding_mask)
            dec_out = self.decoder(
                tgt_embedded, enc_out, tgt_causal_mask, src_padding_mask
            )

        logits = self.output_proj(dec_out)

        if return_attention:
            return logits, enc_attn, dec_self_attn, dec_cross_attn
        return logits

    @torch.no_grad()
    def generate(
        self,
        src: torch.Tensor,
        max_len: int,
        tokenizer,
    ) -> torch.Tensor:
        """Décodage autorégressif : prédit token par token jusqu'à [PAD]."""
        self.eval()
        batch_size = src.size(0)
        device = src.device

        src_padding_mask = self._make_padding_mask(src)
        src_embedded = self.dropout(
            self.pos_encoding(self.embedding(src) * (self.d_model**0.5))
        )
        enc_out = self.encoder(src_embedded, src_padding_mask)

        decoder_input = torch.full(
            (batch_size, 1),
            tokenizer.stoi["="],
            dtype=torch.long,
            device=device,
        )

        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)

        for _ in range(max_len):
            tgt_embedded = self.dropout(
                self.pos_encoding(
                    self.embedding(decoder_input) * (self.d_model**0.5)
                )
            )
            causal_mask = self._make_causal_mask(decoder_input.size(1), device)
            dec_out = self.decoder(
                tgt_embedded, enc_out, causal_mask, src_padding_mask
            )
            logits = self.output_proj(dec_out[:, -1:, :])
            next_token = logits.argmax(dim=-1)
            decoder_input = torch.cat([decoder_input, next_token], dim=1)

            finished = finished | (next_token.squeeze(-1) == self.pad_token_id)
            if finished.all():
                break

        return decoder_input