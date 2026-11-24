import json
import torch
import pytest
from pathlib import Path
from src.config import Config
from src.tokenizer import CharTokenizer
from src.model import TransformerSeq2Seq
from src.model_utils import (
    save_model,
    load_model,
    predict,
    predict_batch,
    evaluate_pairs,
    generate_tricky_pairs,
    save_run,
    load_run,
    load_latest_run,
    load_best_run,
    list_runs,
)


@pytest.fixture
def cfg():
    return Config(
        d_model=32,
        n_heads=2,
        d_ff=64,
        n_encoder_layers=2,
        n_decoder_layers=2,
        max_seq_len=20,
    )


@pytest.fixture
def model(cfg):
    return TransformerSeq2Seq(
        vocab_size=cfg.vocab_size,
        d_model=cfg.d_model,
        n_heads=cfg.n_heads,
        d_ff=cfg.d_ff,
        n_encoder_layers=cfg.n_encoder_layers,
        n_decoder_layers=cfg.n_decoder_layers,
        dropout=cfg.dropout,
        max_seq_len=cfg.max_seq_len,
        positional=cfg.positional,
        pad_token_id=cfg.pad_token_id,
    )


@pytest.fixture
def tokenizer(cfg):
    return CharTokenizer(cfg)


# ────────────────────────────────────────
#  Ancienne API (compatibilité)
# ────────────────────────────────────────


class TestModelUtils:
    def test_save_and_load_roundtrip(self, model, cfg, tmp_path):
        path = tmp_path / "model.pt"
        save_model(model, cfg, path)
        loaded_model, loaded_cfg = load_model(path, TransformerSeq2Seq)
        assert loaded_cfg.d_model == cfg.d_model
        assert loaded_cfg.n_heads == cfg.n_heads
        for p1, p2 in zip(model.parameters(), loaded_model.parameters()):
            assert torch.allclose(p1, p2)

    def test_load_on_device(self, model, cfg, tmp_path):
        path = tmp_path / "model.pt"
        save_model(model, cfg, path)
        loaded, _ = load_model(path, TransformerSeq2Seq, device=torch.device("cpu"))
        assert next(loaded.parameters()).device.type == "cpu"

    def test_save_creates_directory(self, model, cfg, tmp_path):
        path = tmp_path / "subdir" / "model.pt"
        save_model(model, cfg, path)
        assert path.exists()

    def test_loaded_model_generates(self, model, cfg, tmp_path, tokenizer):
        path = tmp_path / "model.pt"
        save_model(model, cfg, path)
        loaded, _ = load_model(path, TransformerSeq2Seq)
        src = torch.randint(0, cfg.vocab_size, (1, 5))
        out = loaded.generate(src, max_len=3, tokenizer=tokenizer)
        assert out.size(0) == 1
        assert out.size(1) >= 1


# ────────────────────────────────────────
#  Nouvelles fonctions — Prédiction
# ────────────────────────────────────────


class TestPredict:
    def test_predict_returns_string(self, model, tokenizer):
        pred = predict(model, tokenizer, "1+2=")
        assert isinstance(pred, str)

    def test_predict_batch(self, model, tokenizer):
        preds = predict_batch(model, tokenizer, ["1+2=", "5+3="], max_len=5)
        assert len(preds) == 2
        assert all(isinstance(p, str) for p in preds)

    def test_evaluate_pairs_list_of_dicts(self, model, tokenizer):
        pairs = [("1+2=", "3"), ("9-4=", "5")]
        results = evaluate_pairs(model, tokenizer, pairs, max_len=5)
        assert len(results) == 2
        for r in results:
            assert set(r.keys()) == {
                "expr",
                "expected",
                "predicted",
                "correct",
                "type_key",
            }

    def test_evaluate_pairs_type_key(self, model, tokenizer):
        pairs = [("12+34=", "46")]
        results = evaluate_pairs(model, tokenizer, pairs, max_len=5)
        assert results[0]["type_key"] == "2D+2D=2D"


# ────────────────────────────────────────
#  Nouvelles fonctions — Tricky pairs
# ────────────────────────────────────────


class TestGenerateTrickyPairs:
    def test_returns_list_of_tuples(self):
        pairs = generate_tricky_pairs(3, ["+", "-"], n=10, seed=42)
        assert len(pairs) == 10
        for expr, expected in pairs:
            assert isinstance(expr, str)
            assert isinstance(expected, str)
            assert expr.endswith("=")

    def test_all_have_valid_results(self):
        pairs = generate_tricky_pairs(3, ["+", "-"], n=5, seed=0)
        for expr, expected in pairs:
            src = expr.rstrip("=")
            op_idx = max(src.find("+"), src.find("-"))
            a = int(src[:op_idx])
            op_str = src[op_idx]
            b = int(src[op_idx + 1 :])
            if op_str == "+":
                assert str(a + b) == expected
            else:
                assert str(a - b) == expected

    def test_respects_operators(self):
        pairs = generate_tricky_pairs(3, ["+"], n=5, seed=42)
        for expr, _ in pairs:
            assert "+" in expr

    def test_reproducible_with_seed(self):
        p1 = generate_tricky_pairs(3, ["+"], n=10, seed=42)
        p2 = generate_tricky_pairs(3, ["+"], n=10, seed=42)
        assert p1 == p2


# ────────────────────────────────────────
#  Nouvelles fonctions — Save / Load Run
# ────────────────────────────────────────


class TestSaveLoadRun:
    def test_save_and_load_roundtrip(self, model, cfg, tmp_path):
        config_id, run_id = save_run(model, cfg, base_dir=str(tmp_path))
        assert isinstance(config_id, str)
        assert config_id.startswith("cfg_")
        assert run_id == 1

        loaded_model, loaded_cfg, results = load_run(
            config_id, run_id, TransformerSeq2Seq, base_dir=str(tmp_path)
        )
        assert loaded_cfg.d_model == cfg.d_model
        for p1, p2 in zip(model.parameters(), loaded_model.parameters()):
            assert torch.allclose(p1, p2)
        assert results == {}

    def test_save_with_history_and_metrics(self, model, cfg, tmp_path):
        history = [{"train": {"loss": 0.5}, "eval": {"loss": 0.6}}]
        metrics = {"val_seq_acc": 0.85}
        config_id, run_id = save_run(
            model, cfg, history=history, metrics=metrics, base_dir=str(tmp_path)
        )
        _, _, results = load_run(config_id, run_id, TransformerSeq2Seq, base_dir=str(tmp_path))
        assert results["history"] == history
        assert results["metrics"] == metrics

    def test_two_runs_same_config_increment_id(self, model, cfg, tmp_path):
        cfg1, id1 = save_run(model, cfg, base_dir=str(tmp_path))
        cfg2, id2 = save_run(model, cfg, base_dir=str(tmp_path))
        assert cfg1 == cfg2
        assert id1 == 1
        assert id2 == 2

    def test_config_json_created(self, model, cfg, tmp_path):
        config_id, _ = save_run(model, cfg, base_dir=str(tmp_path))
        config_path = tmp_path / config_id / "config.json"
        assert config_path.exists()
        with open(config_path) as f:
            data = json.load(f)
        assert data["d_model"] == cfg.d_model

    def test_list_runs(self, model, cfg, tmp_path):
        save_run(model, cfg, metrics={"val_seq_acc": 0.9}, base_dir=str(tmp_path))
        save_run(model, cfg, metrics={"val_seq_acc": 0.95}, base_dir=str(tmp_path))
        runs = list_runs(base_dir=str(tmp_path))
        assert len(runs) == 2
        assert all(len(e) == 3 for e in runs)
        assert all(isinstance(e[0], str) for e in runs)
        assert all(isinstance(e[1], int) for e in runs)

    def test_load_best_run(self, model, cfg, tmp_path):
        save_run(model, cfg, metrics={"val_seq_acc": 0.8}, base_dir=str(tmp_path))
        save_run(model, cfg, metrics={"val_seq_acc": 0.95}, base_dir=str(tmp_path))
        _, _, _, config_id, run_id = load_best_run(
            TransformerSeq2Seq, metric="val_seq_acc", base_dir=str(tmp_path)
        )
        assert run_id == 2

    def test_load_latest_run(self, model, cfg, tmp_path):
        save_run(model, cfg, base_dir=str(tmp_path))
        save_run(model, cfg, base_dir=str(tmp_path))
        _, _, _, config_id, run_id = load_latest_run(
            TransformerSeq2Seq, base_dir=str(tmp_path)
        )
        assert run_id == 2

    def test_load_best_run_not_found_raises(self, tmp_path):
        with pytest.raises(ValueError, match="Aucun run trouvé"):
            load_best_run(TransformerSeq2Seq, base_dir=str(tmp_path))

    def test_checkpoint_pt_exists(self, model, cfg, tmp_path):
        config_id, run_id = save_run(model, cfg, base_dir=str(tmp_path))
        ckpt = tmp_path / config_id / f"run_{run_id:03d}" / "checkpoint.pt"
        assert ckpt.exists()