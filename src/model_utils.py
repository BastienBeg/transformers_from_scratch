"""Construction, prédiction et chargement du Transformer français."""

from dataclasses import asdict, dataclass
from hashlib import md5
import json
from pathlib import Path
import re

import torch
from torch import nn
from torch.nn import functional as F

from src.config import Config
from src.tokenizer import Tokenizer
from src.model import TransformerSeq2Seq


RUNS_DIR = Path(__file__).resolve().parent.parent / "models" / "runs"
DEMO_RUN = "cfg_f6a2b296/run_001"
RUN_PATTERN = re.compile(r"cfg_[0-9a-f]{8}/run_[0-9]{3,}")


def make_model(config: Config) -> TransformerSeq2Seq:
    return TransformerSeq2Seq(
        vocab_size=config.vocab_size,
        d_model=config.d_model,
        n_heads=config.n_heads,
        d_ff=config.d_ff,
        n_encoder_layers=config.n_encoder_layers,
        n_decoder_layers=config.n_decoder_layers,
        dropout=config.dropout,
        max_seq_len=config.max_seq_len,
        positional=config.positional,
        pad_token_id=config.pad_token_id,
    )


@torch.inference_mode()
def generate_words(
    model: nn.Module, tokenizer: Tokenizer, source: torch.Tensor
) -> torch.Tensor:
    """Génère librement, avec [PAD] après le premier [EOS] de chaque ligne."""
    model.eval()
    source = source.to(next(model.parameters()).device)
    prefix = source.new_full((len(source), 1), tokenizer.bos_id)
    finished = torch.zeros(len(source), dtype=torch.bool, device=source.device)
    for _ in range(tokenizer.max_result_tokens):
        # Le dernier logit prédit le token qui suit le préfixe courant.
        next_ids = model(source, prefix)[:, -1].argmax(dim=-1)
        next_ids = next_ids.masked_fill(finished, tokenizer.pad_id)
        prefix = torch.cat((prefix, next_ids[:, None]), dim=1)
        finished |= next_ids == tokenizer.eos_id
        if finished.all():
            break
    generated = prefix[:, 1:]
    return F.pad(
        generated,
        (0, tokenizer.max_result_tokens - generated.size(1)),
        value=tokenizer.pad_id,
    )


@dataclass(frozen=True)
class Prediction:
    text: str
    terminated: bool
    matches_claim: bool | None


def predict(
    model: nn.Module, tokenizer: Tokenizer, expression: str
) -> Prediction:
    source, claim = tokenizer.encode_expression(expression)
    generated = generate_words(model, tokenizer, torch.tensor([source], dtype=torch.long))
    return _prediction(tokenizer, generated[0].tolist(), claim)


def _prediction(tokenizer, ids, claim) -> Prediction:
    text = tokenizer.decode_result(ids)
    terminated = tokenizer.eos_id in ids
    return Prediction(text, terminated, None if claim is None else terminated and text == claim)


@torch.inference_mode()
def inspect_attention(model, tokenizer, expression):
    """Aligne les lignes d’attention sur les étapes du décodage libre."""
    source_ids, claim = tokenizer.encode_expression(expression)
    source = torch.tensor([source_ids], dtype=torch.long, device=next(model.parameters()).device)
    ids = generate_words(model, tokenizer, source)[0].tolist()
    if tokenizer.eos_id in ids:
        ids = ids[:ids.index(tokenizer.eos_id) + 1]
    # Un préfixe décalé donne une ligne d’attention par token prédit.
    prefix = [tokenizer.bos_id, *ids[:-1]]
    _, encoder, decoder_self, cross = model(
        source, source.new_tensor([prefix]), return_attention=True
    )
    return {
        "prediction": _prediction(tokenizer, ids, claim),
        "src_tokens": [tokenizer.vocab[index] for index in source_ids],
        "tgt_tokens": [tokenizer.vocab[index] for index in prefix],
        "output_tokens": [tokenizer.vocab[index] for index in ids],
        "encoder": torch.stack(encoder).squeeze(1),
        "decoder_self": torch.stack(decoder_self).squeeze(1),
        "decoder_cross": torch.stack(cross).squeeze(1),
    }


def _make_config_id(config) -> str:
    """ID unique dérivé du contenu de la config (déterministe)."""
    raw = str(sorted(config.__dict__.items()))
    h = md5(raw.encode()).hexdigest()[:8]
    return f"cfg_{h}"


def _find_next_run_id(runs_dir: Path) -> int:
    if not runs_dir.exists():
        return 1
    ids = []
    for d in runs_dir.iterdir():
        if d.is_dir() and d.name.startswith("run_"):
            try:
                ids.append(int(d.name.split("_")[1]))
            except (IndexError, ValueError):
                continue
    return max(ids) + 1 if ids else 1


def save_run(
    model: nn.Module,
    config: Config,
    history: list[dict],
    metrics: dict,
    base_dir: str | Path = RUNS_DIR,
) -> tuple[str, int]:
    """Sauvegarde les tenseurs, la configuration JSON et les résultats du run."""
    config_id = _make_config_id(config)
    config_dir = Path(base_dir) / config_id
    config_dir.mkdir(parents=True, exist_ok=True)

    run_id = _find_next_run_id(config_dir)
    while True:
        run_dir = config_dir / f"run_{run_id:03d}"
        try:
            run_dir.mkdir()
            break
        except FileExistsError:
            run_id += 1

    config_path = config_dir / "config.json"
    if not config_path.exists():
        temporary_config = run_dir / "config.json.tmp"
        temporary_config.write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")
        temporary_config.replace(config_path)

    torch.save(model.state_dict(), run_dir / "checkpoint.pt")
    # La démo découvre le run une fois son journal publié.
    temporary_results = run_dir / "results.json.tmp"
    temporary_results.write_text(
        json.dumps({"history": history, "metrics": metrics}, indent=2),
        encoding="utf-8",
    )
    temporary_results.replace(run_dir / "results.json")
    return config_id, run_id


def read_run(run: str, tokenizer, directory: Path) -> tuple[Config, dict, Path]:
    """Lit la configuration et les métriques sans charger les poids."""
    root = Path(directory).resolve()
    if not RUN_PATTERN.fullmatch(run):
        raise FileNotFoundError(f"Run indisponible : {run}")
    run_dir = root / run
    config_path = run_dir.parent / "config.json"
    results_path = run_dir / "results.json"
    checkpoint = run_dir / "checkpoint.pt"
    if any(not path.resolve().is_relative_to(root) or not path.is_file()
           for path in (config_path, results_path, checkpoint)):
        raise FileNotFoundError(f"Run indisponible : {run}")

    settings = json.loads(config_path.read_text(encoding="utf-8"))
    settings["vocab"] = tuple(settings["vocab"])
    config = Config(**settings)
    if (
        config.vocab != tokenizer.vocab
        or config.max_generated_len != tokenizer.max_result_tokens
        or config.pad_token_id != tokenizer.pad_id
        or config.max_seq_len < tokenizer.max_source_tokens
    ):
        raise ValueError(f"Le tokenizer ne correspond pas au checkpoint {run}.")
    results = json.loads(results_path.read_text(encoding="utf-8"))
    return config, results, checkpoint


def load_run(run: str, tokenizer, directory: Path = RUNS_DIR):
    config, results, checkpoint = read_run(run, tokenizer, directory)
    model = make_model(config)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    return model, config, results
