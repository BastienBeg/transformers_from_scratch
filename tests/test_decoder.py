import torch
import pytest
from src.encoder import Encoder
from src.decoder import Decoder


class TestDecoder:
    @pytest.fixture
    def encoder(self):
        return Encoder(d_model=128, n_heads=4, d_ff=512, n_layers=3)

    @pytest.fixture
    def decoder(self):
        return Decoder(d_model=128, n_heads=4, d_ff=512, n_layers=3)

    def test_forward_shape(self, decoder, encoder):
        B, S_enc, S_dec, D = 2, 10, 5, 128
        src = torch.randn(B, S_enc, D)
        tgt = torch.randn(B, S_dec, D)
        enc_out = encoder(src)
        out = decoder(tgt, enc_out)
        assert out.shape == (B, S_dec, D)

    def test_with_causal_mask(self, decoder, encoder):
        B, S_enc, S_dec, D = 2, 10, 5, 128
        src = torch.randn(B, S_enc, D)
        tgt = torch.randn(B, S_dec, D)
        causal_mask = torch.tril(torch.ones(S_dec, S_dec)).unsqueeze(0).unsqueeze(0)
        enc_out = encoder(src)
        out = decoder(tgt, enc_out, causal_mask)
        assert out.shape == (B, S_dec, D)

    def test_with_padding_mask(self, decoder, encoder):
        B, S_enc, S_dec, D = 2, 10, 5, 128
        src = torch.randn(B, S_enc, D)
        tgt = torch.randn(B, S_dec, D)
        pad_mask = torch.ones(B, 1, 1, S_enc)
        pad_mask[:, :, :, 6:] = 0
        causal_mask = torch.tril(torch.ones(S_dec, S_dec)).unsqueeze(0).unsqueeze(0)
        enc_out = encoder(src)
        out = decoder(tgt, enc_out, causal_mask, pad_mask)
        assert out.shape == (B, S_dec, D)

    def test_output_differs_from_input(self, decoder, encoder):
        B, S_enc, S_dec, D = 1, 5, 3, 128
        src = torch.randn(B, S_enc, D)
        tgt = torch.randn(B, S_dec, D)
        enc_out = encoder(src)
        out = decoder(tgt, enc_out)
        assert not torch.allclose(tgt, out)

    def test_gradients_flow(self, decoder, encoder):
        B, S_enc, S_dec, D = 2, 5, 3, 128
        src = torch.randn(B, S_enc, D)
        tgt = torch.randn(B, S_dec, D, requires_grad=True)
        enc_out = encoder(src)
        out = decoder(tgt, enc_out)
        loss = out.sum()
        loss.backward()
        assert tgt.grad is not None

    def test_cross_attention_changes_with_encoder(self, decoder, encoder):
        B, S_enc, S_dec, D = 1, 5, 3, 128
        tgt = torch.randn(B, S_dec, D)
        src1 = torch.randn(B, S_enc, D)
        src2 = torch.randn(B, S_enc, D)
        enc_out1 = encoder(src1)
        enc_out2 = encoder(src2)
        out1 = decoder(tgt, enc_out1)
        out2 = decoder(tgt, enc_out2)
        assert not torch.allclose(out1, out2)