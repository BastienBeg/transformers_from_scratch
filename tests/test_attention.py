import torch
import pytest
from src.attention import MultiHeadAttention


class TestMultiHeadAttention:
    @pytest.fixture
    def attn(self):
        return MultiHeadAttention(d_model=128, n_heads=4)

    def test_basic_forward(self, attn):
        B, S, D = 2, 10, 128
        x = torch.randn(B, S, D)
        out, _ = attn(x, x, x)
        assert out.shape == (B, S, D)

    def test_cross_attention(self, attn):
        B, S_q, S_kv, D = 2, 5, 10, 128
        q = torch.randn(B, S_q, D)
        kv = torch.randn(B, S_kv, D)
        out, _ = attn(q, kv, kv)
        assert out.shape == (B, S_q, D)

    def test_causal_mask(self, attn):
        B, S, D = 2, 5, 128
        x = torch.randn(B, S, D)
        mask = torch.tril(torch.ones(S, S)).unsqueeze(0).unsqueeze(0)
        out, weights = attn(x, x, x, mask=mask, return_attention=True)
        assert out.shape == (B, S, D)
        assert weights.shape == (B, attn.n_heads, S, S)

    def test_causal_mask_upper_triangular_zero(self, attn):
        B, S, D = 1, 4, 128
        x = torch.randn(B, S, D)
        mask = torch.tril(torch.ones(S, S)).unsqueeze(0).unsqueeze(0)
        _, weights = attn(x, x, x, mask=mask, return_attention=True)
        # weight[0, h, i, j] should be ~0 for j > i
        for h in range(attn.n_heads):
            for i in range(S):
                for j in range(i + 1, S):
                    assert weights[0, h, i, j].item() < 0.01

    def test_padding_mask(self, attn):
        B, S, D = 2, 5, 128
        x = torch.randn(B, S, D)
        pad_mask = torch.ones(B, 1, 1, S)
        pad_mask[:, :, :, 2:] = 0
        out, _ = attn(x, x, x, mask=pad_mask)
        assert out.shape == (B, S, D)

    def test_return_attention(self, attn):
        B, S, D = 1, 4, 128
        x = torch.randn(B, S, D)
        _, weights = attn(x, x, x, return_attention=True)
        assert weights is not None
        assert weights.shape == (B, attn.n_heads, S, S)

    def test_no_return_attention(self, attn):
        B, S, D = 1, 4, 128
        x = torch.randn(B, S, D)
        _, weights = attn(x, x, x, return_attention=False)
        assert weights is None

    def test_gradients_flow(self, attn):
        B, S, D = 2, 5, 128
        x = torch.randn(B, S, D, requires_grad=True)
        out, _ = attn(x, x, x)
        loss = out.sum()
        loss.backward()
        assert x.grad is not None
        assert not torch.allclose(x.grad, torch.zeros_like(x.grad))

    def test_incompatible_d_model_n_heads(self):
        with pytest.raises(ValueError):
            MultiHeadAttention(d_model=127, n_heads=4)

    def test_different_qkv_sources(self, attn):
        B, S, D = 1, 4, 128
        q = torch.randn(B, 3, D)
        k = torch.randn(B, 5, D)
        v = torch.randn(B, 5, D)
        out, _ = attn(q, k, v)
        assert out.shape == (B, 3, D)