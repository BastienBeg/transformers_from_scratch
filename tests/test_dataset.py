import pytest
import torch
from src.config import Config
from src.tokenizer import CharTokenizer
from src.dataset import (
    PairsDataset,
    _eval,
    _op_type,
    collate_fn,
    discover_types,
    generate_balanced_dataset,
    split_by_type,
)


@pytest.fixture
def config():
    return Config(num_digits=2, operators=["+", "-"])


@pytest.fixture
def tokenizer(config):
    return CharTokenizer(config)


@pytest.fixture
def pairs():
    return generate_balanced_dataset(3, ["+", "-"], size=3000, seed=0)


class TestBalancedDataset:
    def test_results_are_correct(self, pairs):
        for expr, result in pairs:
            assert _eval(expr) == int(result)
            assert int(result) >= 0

    def test_no_duplicates(self, pairs):
        assert len(pairs) == len(set(pairs))

    def test_small_types_are_exhausted_not_repeated(self):
        # 1D+1D=1D n'a que 55 paires possibles (a + b <= 9)
        pairs = generate_balanced_dataset(1, ["+"], size=1000, seed=0)
        small = [p for p in pairs if _op_type(*p) == "1D+1D=1D"]
        assert len(small) == 55

    def test_every_type_is_represented(self, pairs):
        types = {_op_type(*p) for p in pairs}
        assert len(types) == len(discover_types(3, ["+", "-"]))

    def test_reproducible_with_seed(self):
        a = generate_balanced_dataset(2, ["+", "-"], size=500, seed=1)
        b = generate_balanced_dataset(2, ["+", "-"], size=500, seed=1)
        assert a == b


class TestSplitByType:
    def test_train_val_disjoint(self, pairs):
        train, val = split_by_type(pairs, train_ratio=0.8, seed=0)
        assert not set(train) & set(val)
        assert len(train) + len(val) == len(pairs)

    def test_each_type_in_train(self, pairs):
        train, _ = split_by_type(pairs, train_ratio=0.8, seed=0)
        assert {_op_type(*p) for p in train} == {_op_type(*p) for p in pairs}


class TestCollateFn:
    def test_shapes(self, config, tokenizer):
        ds = PairsDataset(generate_balanced_dataset(2, ["+", "-"], 50, seed=0))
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
        ds = PairsDataset(generate_balanced_dataset(2, ["+"], 50, seed=0))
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