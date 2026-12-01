import torch
from torch.utils.data import DataLoader

from src.config import Config
from src.dataset import PairsDataset, collate_fn, generate_balanced_dataset
from src.model import TransformerSeq2Seq
from src.model_utils import list_runs
from src.tokenizer import CharTokenizer
from src.train import train


def _setup():
    cfg = Config(num_digits=1, d_model=16, n_heads=2, d_ff=32,
                 n_encoder_layers=1, n_decoder_layers=1, max_seq_len=10)
    tok = CharTokenizer(cfg)
    pairs = generate_balanced_dataset(1, ["+", "-"], size=64, seed=0)
    loader = DataLoader(
        PairsDataset(pairs), batch_size=16,
        collate_fn=lambda b: collate_fn(b, tok, cfg.pad_token_id),
    )
    model = TransformerSeq2Seq(
        cfg.vocab_size, cfg.d_model, cfg.n_heads, cfg.d_ff,
        cfg.n_encoder_layers, cfg.n_decoder_layers, cfg.dropout,
        cfg.max_seq_len, cfg.positional, cfg.pad_token_id,
    )
    return cfg, model, loader


def test_train_returns_history_and_saves_best(tmp_path):
    torch.manual_seed(0)
    cfg, model, loader = _setup()
    history, run_id = train(
        model, loader, loader, n_epochs=2, learning_rate=1e-3,
        pad_token_id=cfg.pad_token_id, device=torch.device("cpu"),
        config=cfg, save_dir=tmp_path,
    )
    assert len(history) == 2
    assert {"train", "eval"} <= history[0].keys()
    runs = list_runs(tmp_path)
    assert run_id is not None and run_id in [r for _, r, _ in runs]
