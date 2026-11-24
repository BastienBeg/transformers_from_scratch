import torch
import pytest
from src.encoder import Encoder


class TestEncoder:
    @pytest.fixture
    def enc(self):
        return Encoder(d_model=128, n_heads=4, d_ff=512, n_layers=3)

    def test_forward_shape(self, enc):
        B, S, D = 2, 10, 128
        x = torch.randn(B, S, D)
        out = enc(x)
        assert out.shape == (B, S, D)

    def test_with_padding_mask(self, enc):
        B, S, D = 2, 10, 128
        x = torch.randn(B, S, D)
        mask = torch.ones(B, 1, 1, S)
        mask[:, :, :, 6:] = 0
        out = enc(x, mask)
        assert out.shape == (B, S, D)

    def test_output_differs_from_input(self, enc):
        B, S, D = 1, 5, 128
        x = torch.randn(B, S, D)
        out = enc(x)
        assert not torch.allclose(x, out)

    def test_gradients_flow(self, enc):
        B, S, D = 2, 5, 128
        x = torch.randn(B, S, D, requires_grad=True)
        out = enc(x)
        loss = out.sum()
        loss.backward()
        assert x.grad is not None

    def test_multiple_layers(self):
        for n in [1, 3, 6]:
            enc = Encoder(d_model=64, n_heads=2, d_ff=256, n_layers=n)
            x = torch.randn(1, 5, 64)
            out = enc(x)
            assert out.shape == (1, 5, 64)