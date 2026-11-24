import torch
import pytest
from src.config import Config
from src.tokenizer import CharTokenizer


@pytest.fixture
def config():
    return Config()


@pytest.fixture
def tokenizer(config):
    return CharTokenizer(config)


class TestCharTokenizer:
    def test_encode_decode_roundtrip(self, tokenizer):
        expr = "54+15="
        ids = tokenizer.encode(expr)
        decoded = tokenizer.decode(ids)
        assert decoded == expr

    def test_batch(self, tokenizer):
        texts = ["12+34=", "5-3="]
        batch = tokenizer.encode_batch(texts)
        decoded = tokenizer.decode_batch(batch)
        assert decoded == texts

    def test_vocab_size(self, tokenizer):
        assert tokenizer.vocab_size == 14

    def test_pad_token_exists(self, tokenizer):
        assert tokenizer.pad_token_id == tokenizer.stoi["[PAD]"]

    def test_pad_sequences(self, tokenizer):
        seqs = [[1, 2, 3], [4, 5]]
        padded = tokenizer.pad_sequences(seqs)
        assert padded.shape == (2, 3)
        assert padded[1, 2].item() == tokenizer.pad_token_id
        assert padded.dtype == torch.long

    def test_unknown_char_raises(self, tokenizer):
        with pytest.raises(KeyError):
            tokenizer.encode("hello")

    def test_each_token_is_single_char(self, config):
        single_char_tokens = [t for t in config.vocab if len(t) == 1]
        tokenizer = CharTokenizer(config)
        for ch in single_char_tokens:
            ids = tokenizer.encode(ch)
            assert tokenizer.decode(ids) == ch