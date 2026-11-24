"""
Fonctions utilitaires : prédiction, évaluation, visualisation,
génération de cas tordus, sauvegarde/chargement par run ID.
"""
import hashlib
import json
import random
import torch
from collections import Counter
from pathlib import Path


# ── Prédiction ──


def predict(
    model: torch.nn.Module, tokenizer, expr: str, max_len: int = 10
) -> str:
    """Prédit le résultat d'une expression unique (ex: ``"54+39="`` → ``"93"``)."""
    src = torch.tensor([tokenizer.encode(expr)])
    out = model.generate(src, max_len=max_len, tokenizer=tokenizer)
    decoded = tokenizer.decode(out[0].tolist())
    pred = decoded.replace("=", "").replace("[PAD]", "").strip()
    pred = pred[::-1].lstrip("0") or "0"
    return pred


def predict_batch(
    model: torch.nn.Module, tokenizer, expressions: list[str], max_len: int = 10
) -> list[str]:
    return [predict(model, tokenizer, e, max_len) for e in expressions]


# ── Évaluation par paires ──


def _type_key(expr: str, expected: str) -> str:
    e = expr.rstrip("=")
    op_idx = max(e.find("+"), e.find("-"))
    a, b = e[:op_idx], e[op_idx + 1 :]
    op = e[op_idx]
    return f"{len(a)}D{op}{len(b)}D={len(expected)}D"


def evaluate_pairs(
    model: torch.nn.Module,
    tokenizer,
    pairs: list[tuple[str, str]],
    max_len: int = 10,
) -> list[dict]:
    """Évalue le modèle sur des ``(expression, résultat_attendu)``.

    Retourne une liste de dicts : ``{expr, expected, predicted, correct, type_key}``.
    """
    results = []
    for expr, expected in pairs:
        pred = predict(model, tokenizer, expr, max_len)
        correct = pred == expected
        results.append(
            {
                "expr": expr,
                "expected": expected,
                "predicted": pred,
                "correct": correct,
                "type_key": _type_key(expr, expected),
            }
        )
    return results


# ── Affichage ──


def print_evaluation(results: list[dict], title: str = "Evaluation") -> None:
    """Affiche un tableau complet : overall accuracy + breakdown par type."""
    by_type: dict[str, list[dict]] = {}
    for r in results:
        by_type.setdefault(r["type_key"], []).append(r)

    total = len(results)
    n_correct = sum(1 for r in results if r["correct"])
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")
    print(f"  Overall : {n_correct}/{total}  ({100 * n_correct / total:.1f}%)")
    print(f"{'=' * 60}")
    print(f"  {'Type':<20} {'Correct':>10} {'Total':>8} {'Acc':>8}")
    print(f"  {'-' * 48}")
    for key in sorted(by_type):
        items = by_type[key]
        ok = sum(1 for r in items if r["correct"])
        n = len(items)
        print(f"  {key:<20} {ok:>5}/{n:<3} {n:>8} {100 * ok / n:>7.1f}%")
    print(f"{'=' * 60}\n")


def show_predictions(results: list[dict], n: int | None = None) -> None:
    """Affiche les prédictions individuelles (les n premières)."""
    if n is not None:
        results = results[:n]
    print(f"  {'Expr':<20} {'Expected':>10} {'Predicted':>10}  {'Status'}")
    print(f"  {'-' * 50}")
    for r in results:
        mark = "✓" if r["correct"] else "✗"
        print(
            f"  {r['expr']:<20} {r['expected']:>10} {r['predicted']:>10}  {mark}"
        )


def show_wrong_predictions(results: list[dict], n: int = 20) -> None:
    """Filtre et montre les prédictions erronées."""
    wrong = [r for r in results if not r["correct"]]
    if not wrong:
        print("  Aucune erreur !")
        return
    print(f"  {len(wrong)} erreurs (affichage des {min(n, len(wrong))} premières)")
    show_predictions(wrong, n=n)


# ── Cas tordus ──


def generate_tricky_pairs(
    num_digits: int, operators: list[str], n: int = 20, seed: int = 42
) -> list[tuple[str, str]]:
    """Génère des opérations « tordues » : retenues, zéros, emprunts, limites.

    Inclut des templates comme ``{hi - 1}+1=`` (retenue max),
    ``10{'0'*(n-1)}-1=`` (emprunt max), etc.
    """
    rng = random.Random(seed)
    pairs: list[tuple[str, str]] = []
    add = "+" in operators
    sub = "-" in operators

    templates: list[str] = []
    hi = 10**num_digits - 1

    if add:
        templates += [
            f"{hi // 2 + 1}+{hi // 2}=",
            f"{hi - 1}+1=",
            f"9{'0' * (num_digits - 2)}9+1=",
        ]
    if sub:
        templates += [
            f"10{'0' * (num_digits - 1)}-1=",
        ]

    for t in templates:
        result = _eval(t)
        pairs.append((t, str(result)))

    while len(pairs) < n:
        op = rng.choice(operators)
        if op == "+":
            a = rng.randint(0, hi)
            b = rng.randint(0, hi)
            result = a + b
        else:
            a = rng.randint(0, hi)
            b = rng.randint(0, a)
            result = a - b
        expr = f"{a}{op}{b}="
        result_str = str(result)
        if result == 0 or "0" in result_str or result_str[0] == result_str[-1]:
            pairs.append((expr, result_str))
        if len(pairs) >= n:
            break

    return pairs[:n]


def _eval(expr: str) -> int:
    expr = expr.rstrip("=")
    op_idx = max(expr.find("+"), expr.find("-"))
    a = int(expr[:op_idx])
    op = expr[op_idx]
    b = int(expr[op_idx + 1 :])
    return a + b if op == "+" else a - b


# ── Extraction d'attention ──


@torch.no_grad()
def get_attention(
    model: torch.nn.Module, tokenizer, expr: str, max_len: int = 10
) -> dict:
    """Extrait les poids d'attention pour une expression.

    Retourne un dict :
    ``{encoder, decoder_self, decoder_cross, src_tokens, tgt_tokens}``
    avec les tenseurs de forme ``(n_layers, n_heads, seq_len, seq_len)``.
    """
    model.eval()
    B = 1
    src_ids = torch.tensor([tokenizer.encode(expr)])

    tgt_ids = torch.full((B, 1), tokenizer.stoi["="], dtype=torch.long)
    for _ in range(max_len):
        logits = model(src_ids, tgt_ids)
        next_token = logits[:, -1:, :].argmax(dim=-1)
        tgt_ids = torch.cat([tgt_ids, next_token], dim=1)
        if next_token.item() == model.pad_token_id:
            tgt_ids = tgt_ids[:, :-1]
            break

    _, enc_attn, dec_self_attn, dec_cross_attn = model(
        src_ids, tgt_ids, return_attention=True
    )

    enc = torch.stack(enc_attn, dim=0).squeeze(1)
    dec_self = torch.stack(dec_self_attn, dim=0).squeeze(1)
    dec_cross = torch.stack(dec_cross_attn, dim=0).squeeze(1)

    return {
        "encoder": enc,
        "decoder_self": dec_self,
        "decoder_cross": dec_cross,
        "src_tokens": [tokenizer.itos[i] for i in src_ids[0].tolist()],
        "tgt_tokens": [tokenizer.itos[i] for i in tgt_ids[0].tolist()],
    }


# ── Sauvegarde / Chargement (par config + run ID) ──
#
# Structure sur disque :
#   models/cfg_{hash}/config.json
#   models/cfg_{hash}/run_001/checkpoint.pt + results.json
#   models/cfg_{hash}/run_002/checkpoint.pt + results.json
#   …


def _make_config_id(config) -> str:
    """ID unique dérivé du contenu de la config (déterministe)."""
    raw = str(sorted(config.__dict__.items()))
    h = hashlib.md5(raw.encode()).hexdigest()[:8]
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
    model: torch.nn.Module,
    config,
    history: list | None = None,
    metrics: dict | None = None,
    base_dir: str | Path = "models",
) -> tuple[str, int]:
    """Sauvegarde model + config + résultats dans ``models/{config_id}/run_{id:03d}/``.

    Retourne ``(config_id, run_id)``.
    """
    base_dir = Path(base_dir)
    config_id = _make_config_id(config)
    runs_dir = base_dir / config_id
    runs_dir.mkdir(parents=True, exist_ok=True)

    config_path = runs_dir / "config.json"
    if not config_path.exists():
        _serialize_config(config, config_path)

    run_id = _find_next_run_id(runs_dir)
    run_dir = runs_dir / f"run_{run_id:03d}"
    run_dir.mkdir(parents=True, exist_ok=True)

    torch.save(
        {"model_state_dict": model.state_dict(), "config": config},
        run_dir / "checkpoint.pt",
    )

    results: dict = {}
    if history is not None:
        results["history"] = history
    if metrics is not None:
        results["metrics"] = metrics
    if results:
        with open(run_dir / "results.json", "w") as f:
            json.dump(results, f, indent=2, default=str)

    print(f"  → {config_id}/run_{run_id:03d}/")
    return config_id, run_id


def _serialize_config(config, path: Path) -> None:
    d = {k: v for k, v in config.__dict__.items() if not k.startswith("_")}
    with open(path, "w") as f:
        json.dump(d, f, indent=2, default=str)


def load_run(
    config_id: str,
    run_id: int,
    model_cls: type,
    device: torch.device | None = None,
    base_dir: str | Path = "models",
) -> tuple[torch.nn.Module, object, dict]:
    """Charge ``models/{config_id}/run_{run_id:03d}/``.

    Retourne ``(model, config, results_dict)``.
    """
    base_dir = Path(base_dir)
    run_dir = base_dir / config_id / f"run_{run_id:03d}"
    ckpt_path = run_dir / "checkpoint.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Aucun checkpoint : {ckpt_path} (config={config_id}, run={run_id})"
        )

    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    model = model_cls(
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
    model.load_state_dict(checkpoint["model_state_dict"])
    if device is not None:
        model = model.to(device)
    else:
        model.eval()

    results = {}
    results_path = run_dir / "results.json"
    if results_path.exists():
        with open(results_path) as f:
            results = json.load(f)

    return model, config, results


def list_runs(
    base_dir: str | Path = "models",
) -> list[tuple[str, int, dict]]:
    """Liste tous les runs disponibles : ``[(config_id, run_id, metrics), …]``."""
    base_dir = Path(base_dir)
    if not base_dir.exists():
        return []
    entries = []
    for config_dir in base_dir.iterdir():
        if not config_dir.is_dir() or not config_dir.name.startswith("cfg_"):
            continue
        config_id = config_dir.name
        for run_dir in sorted(config_dir.iterdir()):
            if not run_dir.is_dir() or not run_dir.name.startswith("run_"):
                continue
            try:
                run_id = int(run_dir.name.split("_")[1])
            except (IndexError, ValueError):
                continue
            metrics = {}
            results_path = run_dir / "results.json"
            if results_path.exists():
                with open(results_path) as f:
                    data = json.load(f)
                metrics = data.get("metrics", {})
            entries.append((config_id, run_id, metrics))
    return entries


def load_best_run(
    model_cls: type,
    metric: str = "val_seq_acc",
    device: torch.device | None = None,
    base_dir: str | Path = "models",
) -> tuple[torch.nn.Module, object, dict, str, int]:
    """Charge le run avec la meilleure métrique, toutes configs confondues.

    Retourne ``(model, config, results, config_id, run_id)``.
    """
    runs = list_runs(base_dir)
    if not runs:
        raise ValueError(f"Aucun run trouvé dans {base_dir}")

    best_val = float("-inf")
    best_entry = None
    for config_id, run_id, metrics in runs:
        val = metrics.get(metric)
        if val is not None and val > best_val:
            best_val = val
            best_entry = (config_id, run_id)

    if best_entry is None:
        raise ValueError(
            f"Aucun run trouvé avec la métrique '{metric}' dans {base_dir}"
        )

    config_id, run_id = best_entry
    model, config, results = load_run(config_id, run_id, model_cls, device, base_dir)
    return model, config, results, config_id, run_id


def load_latest_run(
    model_cls: type,
    device: torch.device | None = None,
    base_dir: str | Path = "models",
) -> tuple[torch.nn.Module, object, dict, str, int]:
    """Charge le dernier run (ID max) toutes configs confondues."""
    runs = list_runs(base_dir)
    if not runs:
        raise ValueError(f"Aucun run trouvé dans {base_dir}")

    best_entry = max(runs, key=lambda x: x[1])
    config_id, run_id = best_entry[0], best_entry[1]
    model, config, results = load_run(config_id, run_id, model_cls, device, base_dir)
    return model, config, results, config_id, run_id


# ── Ancienne API (compatibilité) ──


def save_model(model: torch.nn.Module, config, path: str | Path) -> None:
    """Sauvegarde dans un fichier ``.pt`` unique (ancienne API)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "config": config}, path)


def load_model(
    path: str | Path, model_cls: type, tokenizer=None, device=None
):
    """Charge depuis un fichier ``.pt`` (ancienne API)."""
    path = Path(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    model = model_cls(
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
    model.load_state_dict(checkpoint["model_state_dict"])
    if device is not None:
        model = model.to(device)
    else:
        model.eval()
    return model, config