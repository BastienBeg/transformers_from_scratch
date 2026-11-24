import pytest
import torch
from src.config import Config
from src.tokenizer import CharTokenizer
from src.dataset import ArithmeticDataset, collate_fn, _eval


@pytest.fixture
def config():
    return Config(num_digits=2, operators=["+", "-"])


@pytest.fixture
def tokenizer(config):
    return CharTokenizer(config)


class TestArithmeticDataset:
    def test_length(self, config):
        ds = ArithmeticDataset(2, ["+"], 100, seed=0)
        assert len(ds) == 100

    def test_format(self, config):
        ds = ArithmeticDataset(2, ["+"], 10, seed=0)
        expr, result = ds[0]
        assert "=" in expr
        assert result.isdigit()

    def test_addition_positive(self):
        ds = ArithmeticDataset(2, ["+"], 100, seed=0)
        for expr, result_str in ds.pairs:
            a_str, b_str = expr.split("+")
            a, b = int(a_str), int(b_str[:-1])
            result = int(result_str)
            assert a + b == result

    def test_subtraction_non_negative(self):
        ds = ArithmeticDataset(2, ["-"], 100, seed=0)
        for expr, result_str in ds.pairs:
            a_str, b_str = expr.split("-")
            a, b = int(a_str), int(b_str[:-1])
            result = int(result_str)
            assert a >= b and a - b == result

    def test_multi_operator(self, config):
        ds = ArithmeticDataset(2, ["+", "-"], 100, seed=0)
        assert len(ds) == 100

    def test_two_digit_range(self):
        ds = ArithmeticDataset(2, ["+"], 500, seed=0)
        for expr, _ in ds.pairs:
            a_str, rest = expr.split("+")
            b_str = rest[:-1]
            assert 0 <= int(a_str) <= 99
            assert 0 <= int(b_str) <= 99

    def test_one_digit_works(self):
        ds = ArithmeticDataset(1, ["+"], 10, seed=0)
        for expr, result_str in ds.pairs:
            a_str, b_str = expr.split("+")
            a, b = int(a_str), int(b_str[:-1])
            assert a + b == int(result_str)

    def test_exclude_removes_pairs(self):
        ds1 = ArithmeticDataset(2, ["+"], 50, seed=0)
        exclude = set(ds1.pairs[:10])
        ds2 = ArithmeticDataset(2, ["+"], 50, seed=1, exclude=exclude)
        for pair in exclude:
            assert pair not in ds2.pairs


class TestCollateFn:
    def test_shapes(self, config, tokenizer):
        ds = ArithmeticDataset(2, ["+", "-"], 10, seed=0)
        batch = [ds[i] for i in range(4)]
        src, tgt_in, tgt_out = collate_fn(batch, tokenizer, tokenizer.pad_token_id)
        assert src.ndim == 2
        assert tgt_in.ndim == 2
        assert tgt_out.ndim == 2
        assert src.size(0) == 4
        assert tgt_in.size(0) == 4
        assert tgt_out.size(0) == 4
        assert src.dtype == torch.long
        assert tgt_in.dtype == torch.long
        assert tgt_out.dtype == torch.long

    def test_targets_are_reversed(self, config, tokenizer):
        ds = ArithmeticDataset(2, ["+"], 10, seed=0)
        items = [ds[i] for i in range(4)]
        _, tgt_in, tgt_out = collate_fn(items, tokenizer, tokenizer.pad_token_id)

        for i in range(4):
            expr, result = items[i]
            in_decoded = tokenizer.decode(tgt_in[i].tolist()).replace(tokenizer.pad_token, "")
            out_decoded = tokenizer.decode(tgt_out[i].tolist()).replace(tokenizer.pad_token, "")
            assert in_decoded == "=" + result[::-1]
            assert out_decoded == result[::-1]


class TestEval:
    def test_addition(self):
        assert _eval("5+3=") == 8

    def test_subtraction(self):
        assert _eval("54-15=") == 39

    def test_three_digit(self):
        assert _eval("999+1=") == 1000

    def test_zero(self):
        assert _eval("0+0=") == 0
        assert _eval("5-5=") == 0