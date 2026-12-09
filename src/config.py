"""Configuration du Transformer arithmétique en français."""

from dataclasses import dataclass

from src.tokenizer import Tokenizer


@dataclass(frozen=True)
class Config:
    """Hyperparamètres du Transformer et de son entraînement."""

    vocab: tuple[str, ...]
    max_seq_len: int
    max_generated_len: int
    pad_token_id: int
    seed: int = 42
    d_model: int = 32
    n_heads: int = 2
    d_ff: int = 64
    n_encoder_layers: int = 1
    n_decoder_layers: int = 1
    dropout: float = 0.1
    positional: str = "learned"
    batch_size: int = 128
    learning_rate: float = 1e-3
    split_seed: int = 42
    n_epochs: int | None = None

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @classmethod
    def from_tokenizer(cls, tokenizer: Tokenizer, **settings):
        return cls(
            vocab=tokenizer.vocab,
            max_seq_len=max(tokenizer.max_source_tokens, tokenizer.max_result_tokens),
            max_generated_len=tokenizer.max_result_tokens,
            pad_token_id=tokenizer.pad_id,
            **settings,
        )
