import torch
import pytest
from src.positional import PositionalEncoding


class TestPositionalEncodingLearned:
    def test_shape(self):
        B, S, D = 4, 10, 128
        pe = PositionalEncoding(D, 50, method="learned")
        x = torch.randn(B, S, D)
        out = pe(x)
        assert out.shape == (B, S, D)

    def test_output_differs_from_input(self):
        B, S, D = 2, 5, 64
        pe = PositionalEncoding(D, 20, method="learned")
        x = torch.randn(B, S, D)
        out = pe(x)
        assert not torch.allclose(x, out)

    def test_is_trainable(self):
        pe = PositionalEncoding(32, 10, method="learned")
        assert hasattr(pe, "weight")
        assert pe.weight.requires_grad


class TestPositionalEncodingSinusoidal:
    def test_shape(self):
        B, S, D = 4, 10, 128
        pe = PositionalEncoding(D, 50, method="sinusoidal")
        x = torch.randn(B, S, D)
        out = pe(x)
        assert out.shape == (B, S, D)

    def test_output_differs_from_input(self):
        B, S, D = 2, 5, 64
        pe = PositionalEncoding(D, 20, method="sinusoidal")
        x = torch.randn(B, S, D)
        out = pe(x)
        assert not torch.allclose(x, out)

    def test_same_position_same_encoding(self):
        B, S, D = 2, 5, 64
        pe = PositionalEncoding(D, 20, method="sinusoidal")
        x = torch.randn(B, S, D)
        out1 = pe(x)
        out2 = pe(x)
        assert torch.allclose(out1, out2)

    def test_not_trainable(self):
        pe = PositionalEncoding(32, 10, method="sinusoidal")
        assert sum(p.requires_grad for p in pe.parameters()) == 0


class TestPositionalEncodingErrors:
    def test_invalid_method(self):
        with pytest.raises(ValueError):
            PositionalEncoding(32, 10, method="invalid")

    def test_different_lengths(self):
        B, D = 2, 32
        pe = PositionalEncoding(D, 50, method="sinusoidal")
        x1 = torch.randn(B, 5, D)
        x2 = torch.randn(B, 10, D)
        assert pe(x1).shape == (B, 5, D)
        assert pe(x2).shape == (B, 10, D)