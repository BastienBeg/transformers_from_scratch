from dataclasses import dataclass, field


@dataclass
class Config:
    """Hyperparamètres : data / modèle / entraînement / génération.

    Les propriétés (vocab, vocab_size, pad_token_id) sont dérivées
    automatiquement — pas besoin de les paramétrer à la main.
    """
    # -- Data --
    num_digits: int = 3
    operators: list[str] = field(default_factory=lambda: ["+", "-"])
    pad_token: str = "[PAD]"

    # -- Model --
    d_model: int = 128
    n_heads: int = 4
    d_ff: int = 512
    n_encoder_layers: int = 3
    n_decoder_layers: int = 3
    dropout: float = 0.1
    max_seq_len: int = 30
    positional: str = "learned"  # "learned" | "sinusoidal"

    # -- Training --
    batch_size: int = 64
    learning_rate: float = 1e-3
    n_epochs: int = 20
    train_size: int = 50_000
    eval_size: int = 5_000

    # -- Generation --
    max_generated_len: int = 10

    @property
    def vocab(self) -> list[str]:
        digits = [str(d) for d in range(10)]
        return digits + self.operators + ["=", self.pad_token]

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @property
    def pad_token_id(self) -> int:
        return self.vocab.index(self.pad_token)