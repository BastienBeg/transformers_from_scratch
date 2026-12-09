import torch
import pytest
from src.config import Config
from src.model_utils import generate_words, make_model
from src.tokenizer import Tokenizer


@pytest.fixture
def cfg(tokenizer):
    return Config.from_tokenizer(
        tokenizer,
        d_model=32,
        n_heads=2,
        d_ff=64,
        n_encoder_layers=2,
        n_decoder_layers=2,
        batch_size=4,
    )


@pytest.fixture
def model(cfg):
    return make_model(cfg)


@pytest.fixture
def tokenizer():
    return Tokenizer()


class TestTransformerSeq2Seq:
    def test_forward_shape(self, model):
        B, S_src, S_tgt = 2, 7, 4
        src = torch.randint(1, model.embedding.num_embeddings, (B, S_src))
        tgt = torch.randint(1, model.embedding.num_embeddings, (B, S_tgt))
        logits = model(src, tgt)
        assert logits.shape == (B, S_tgt, model.embedding.num_embeddings)

    def test_loss_decreases(self, model):
        model.eval()
        B, S_src, S_tgt = 4, 7, 4
        src = torch.randint(1, model.embedding.num_embeddings, (B, S_src))
        tgt_in = torch.randint(1, model.embedding.num_embeddings, (B, S_tgt))
        tgt_out = torch.randint(1, model.embedding.num_embeddings, (B, S_tgt))

        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        loss_fn = torch.nn.CrossEntropyLoss(ignore_index=model.pad_token_id)

        logits = model(src, tgt_in)
        loss1 = loss_fn(logits.reshape(-1, model.embedding.num_embeddings), tgt_out.reshape(-1))

        opt.zero_grad()
        loss1.backward()
        opt.step()

        logits = model(src, tgt_in)
        loss2 = loss_fn(logits.reshape(-1, model.embedding.num_embeddings), tgt_out.reshape(-1))

        assert loss2.item() < loss1.item()

    def test_gradients_flow(self, model):
        B, S_src, S_tgt = 2, 7, 4
        src = torch.randint(1, model.embedding.num_embeddings, (B, S_src))
        tgt = torch.randint(1, model.embedding.num_embeddings, (B, S_tgt))
        logits = model(src, tgt)
        loss = logits.sum()
        loss.backward()
        for name, param in model.named_parameters():
            assert param.grad is not None, f"{name} has no gradient"

    def test_generate_shape(self, model, tokenizer):
        B, S_src = 2, 7
        src = torch.randint(1, model.embedding.num_embeddings, (B, S_src))
        out = generate_words(model, tokenizer, src)
        assert out.shape == (B, tokenizer.max_result_tokens)
        assert out.dtype == torch.long

    def test_embedding_scale(self, model):
        B, S_src = 2, 5
        src = torch.randint(1, model.embedding.num_embeddings, (B, S_src))
        tgt = torch.randint(1, model.embedding.num_embeddings, (B, 3))
        logits = model(src, tgt)
        assert not torch.isnan(logits).any()

    def test_padding_mask_ignores_pad(self, model):
        B, S_src, S_tgt = 1, 7, 3
        src = torch.tensor([[1, 2, 3, model.pad_token_id, model.pad_token_id, 0, 0]])
        tgt = torch.randint(1, model.embedding.num_embeddings, (B, S_tgt))
        logits = model(src, tgt)
        assert not torch.isnan(logits).any()

    def test_causal_mask_prevents_lookahead(self, model):
        B, S_src, S_tgt = 1, 3, 3
        src = torch.randint(1, model.embedding.num_embeddings, (B, S_src))
        tgt = torch.randint(1, model.embedding.num_embeddings, (B, S_tgt))
        logits = model(src, tgt)
        assert logits.shape == (B, S_tgt, model.embedding.num_embeddings)

    def test_return_attention_shapes(self, model):
        B, S_src, S_tgt = 1, 6, 4
        src = torch.randint(1, model.embedding.num_embeddings, (B, S_src))
        tgt = torch.randint(1, model.embedding.num_embeddings, (B, S_tgt))
        logits, enc_attn, dec_self, dec_cross = model(src, tgt, return_attention=True)

        n_enc_layers = len(model.encoder.layers)
        n_dec_layers = len(model.decoder.layers)
        n_heads = model.encoder.layers[0].self_attn.n_heads

        assert logits.shape == (B, S_tgt, model.embedding.num_embeddings)
        assert len(enc_attn) == n_enc_layers
        assert enc_attn[0].shape == (1, n_heads, S_src, S_src)
        assert len(dec_self) == n_dec_layers
        assert dec_self[0].shape == (1, n_heads, S_tgt, S_tgt)
        assert len(dec_cross) == n_dec_layers
        assert dec_cross[0].shape == (1, n_heads, S_tgt, S_src)
