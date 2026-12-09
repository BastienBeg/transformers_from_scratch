"""Démo FastAPI du Transformer arithmétique en français."""

from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.model_utils import (
    DEMO_RUN, RUNS_DIR,
    inspect_attention, load_run, predict, read_run,
)
from src.tokenizer import Tokenizer

BASE = Path(__file__).resolve().parent
CONFIG_ID, RUN_NAME = DEMO_RUN.split("/")
RUN_ID = int(RUN_NAME.removeprefix("run_"))
TOKENIZER = Tokenizer()

app = FastAPI(title="Arithmetic Transformer")
app.mount("/static", StaticFiles(directory=BASE / "static"), name="static")


@lru_cache(maxsize=3)
def _load_model(run: str, directory: Path, checkpoint_mtime: int = 0):
    """Réutilise les poids tant que le checkpoint sur disque est le même."""
    model, config, results = load_run(run, TOKENIZER, directory)
    return model, TOKENIZER, config, results


def demo():
    try:
        return _load_model(DEMO_RUN, RUNS_DIR)
    except FileNotFoundError as error:
        raise HTTPException(503, "Le modèle de démo est indisponible.") from error


def _count(module):
    return sum(parameter.numel() for parameter in module.parameters())


def _layer_params(layer, *, decoder=False):
    params = {"self_attn": _count(layer.self_attn), "ffn": _count(layer.ffn), "total": _count(layer)}
    if decoder:
        params["cross_attn"] = _count(layer.cross_attn)
    return params


def _summary(run: str, directory: Path) -> dict:
    config, results, _ = read_run(run, TOKENIZER, directory)
    metrics = results["metrics"]
    # Le score de test est enregistré après la sauvegarde des meilleurs poids.
    test = metrics["test"]["groups"]["total"]
    config_id, run_name = run.split("/")
    run_id = int(run_name.removeprefix("run_"))
    return {
        "config_id": config_id, "run_id": run_id, "best_run_id": run_id,
        "config": asdict(config), "params_estimate": metrics["parameters"],
        "metrics": {"val_exact": metrics["val_exact"], "test": test},
    }


def _official_summary() -> dict:
    try:
        return _summary(DEMO_RUN, RUNS_DIR)
    except FileNotFoundError as error:
        raise HTTPException(503, "Le modèle de démo est indisponible.") from error


def _local_runs():
    for results in sorted(RUNS_DIR.glob("cfg_*/run_*/results.json")):
        run = results.parent.relative_to(RUNS_DIR).as_posix()
        if run == DEMO_RUN:
            continue
        try:
            yield _summary(run, RUNS_DIR)
        except (OSError, KeyError, ValueError, TypeError):
            # Un entraînement en cours ou un dossier incomplet n’est pas sélectionnable.
            continue


def _score(run):
    return run["metrics"]["val_exact"], run["run_id"]


class ModelRequest(BaseModel):
    config_id: str = Field(default=CONFIG_ID, pattern=r"^cfg_[0-9a-f]{8}$")
    run_id: int | None = Field(default=None, ge=1)


def _requested_run(req: ModelRequest) -> str:
    if req.run_id is not None:
        return f"{req.config_id}/run_{req.run_id:03d}"
    if req.config_id == CONFIG_ID:
        return DEMO_RUN
    matches = [run for run in _local_runs() if run["config_id"] == req.config_id]
    if not matches:
        raise HTTPException(404, "Ce modèle est indisponible dans la démo.")
    return f"{req.config_id}/run_{max(matches, key=_score)['run_id']:03d}"


def _select_model(req: ModelRequest):
    run = _requested_run(req)
    if run == DEMO_RUN:
        return _official_summary(), demo()
    try:
        summary = _summary(run, RUNS_DIR)
        checkpoint = RUNS_DIR / run / "checkpoint.pt"
        return summary, _load_model(run, RUNS_DIR, checkpoint.stat().st_mtime_ns)
    except (FileNotFoundError, KeyError) as error:
        raise HTTPException(404, "Ce run est introuvable ou son entraînement est en cours.") from error
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        raise HTTPException(422, "Ce checkpoint est incompatible avec la démo.") from error


@app.get("/")
def index():
    return FileResponse(BASE / "templates" / "index.html", media_type="text/html")


@app.get("/api/configs")
def api_configs():
    configs = {CONFIG_ID: _official_summary()}
    for run in _local_runs():
        key = run["config_id"]
        if key not in configs or (key != CONFIG_ID and _score(run) > _score(configs[key])):
            configs[key] = run
    return list(configs.values())


@app.get("/api/runs")
def api_runs():
    return [[run["config_id"], run["run_id"], run["metrics"]]
            for run in [_official_summary(), *_local_runs()]]


@app.get("/api/runs/best")
def api_best():
    return _official_summary()


@app.post("/api/select")
def api_select(req: ModelRequest):
    summary, _ = _select_model(req)
    return {**summary, "status": "loaded"}


@app.post("/api/architecture")
def api_architecture(req: ModelRequest):
    summary, (model, _, config, _) = _select_model(req)
    return {
        "config_id": summary["config_id"], "config": asdict(config),
        "n_layers": config.n_encoder_layers, "n_decoder_layers": config.n_decoder_layers,
        "n_heads": config.n_heads,
        "params": {
            "embedding": _count(model.embedding), "positional": _count(model.pos_encoding),
            "encoder": [_layer_params(layer) for layer in model.encoder.layers],
            "decoder": [_layer_params(layer, decoder=True) for layer in model.decoder.layers],
            "output_proj": _count(model.output_proj), "total": _count(model),
        },
    }


class ExpressionRequest(ModelRequest):
    expr: str = Field(max_length=512)


def _result(result):
    return {"prediction": result.text, "terminated": result.terminated, "matches_claim": result.matches_claim}


@app.post("/api/predict")
def api_predict(req: ExpressionRequest):
    _, (model, tokenizer, _, _) = _select_model(req)
    try:
        result = predict(model, tokenizer, req.expr)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    return {"expr": req.expr, **_result(result)}


@app.post("/api/attention")
def api_attention(req: ExpressionRequest):
    _, (model, tokenizer, config, _) = _select_model(req)
    try:
        attention = inspect_attention(model, tokenizer, req.expr)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    result = attention.pop("prediction")
    for field in ("encoder", "decoder_self", "decoder_cross"):
        attention[field] = attention[field].tolist()
    return {
        **attention, **_result(result), "n_layers": config.n_encoder_layers,
        "n_decoder_layers": config.n_decoder_layers, "n_heads": config.n_heads,
    }
