import torch
from src.config import Config


class CharTokenizer:
    """Mapping caractère ↔ index, encode/décode, padding batch.

    Le vocabulaire est défini par Config.vocab (0-9, +, -, =, [PAD]).
    """

    def __init__(self, config: Config):
        self.pad_token = config.pad_token
        self.stoi = {ch: i for i, ch in enumerate(config.vocab)}
        self.itos = {i: ch for ch, i in self.stoi.items()}
        self.vocab_size = config.vocab_size
        self.pad_token_id = config.pad_token_id

    def encode(self, text: str) -> list[int]:
        return [self.stoi[ch] for ch in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids)

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return [self.encode(t) for t in texts]

    def decode_batch(self, batch: list[list[int]]) -> list[str]:
        return [self.decode(seq) for seq in batch]

    def pad_sequences(
        self, sequences: list[list[int]], pad_value: int | None = None
    ) -> torch.Tensor:
        """Ajoute du padding à droite pour égaliser les longueurs."""
        if pad_value is None:
            pad_value = self.pad_token_id
        max_len = max(len(s) for s in sequences)
        padded = []
        for seq in sequences:
            padded.append(seq + [pad_value] * (max_len - len(seq)))
        return torch.tensor(padded, dtype=torch.long)