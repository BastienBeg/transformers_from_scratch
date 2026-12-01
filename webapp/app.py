import functools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
import torch
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.model import TransformerSeq2Seq
from src.config import Config
from src.tokenizer import CharTokenizer
from src.model_utils import MODELS_DIR, get_attention, list_runs, load_run, predict

app = FastAPI(title="Arithmetic Transformer")

BASE = Path(__file__).resolve().parent
app.mount("/static", StaticFiles(directory=str(BASE / "static")), name="static")


# ── Cache modèle (modele selectionné) ──

_selected = {"config_id": None, "run_id": None}
_model_cache = {"model": None, "config": None, "tokenizer": None}


_ARCH_PARAMS_CACHE: dict[str, dict] = {}


def _compute_real_params(cfg_dict: dict) -> dict:
    cfg_id = json.dumps(cfg_dict, sort_keys=True)
    if cfg_id in _ARCH_PARAMS_CACHE:
        return _ARCH_PARAMS_CACHE[cfg_id]

    cfg = Config(**cfg_dict)
    dummy = TransformerSeq2Seq(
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

    n_enc = cfg_dict["n_encoder_layers"]
    n_dec = cfg_dict["n_decoder_layers"]
    enc_layers = []
    for i in range(n_enc):
        l = dummy.encoder.layers[i]
        self_attn = sum(p.numel() for p in l.self_attn.parameters())
        ffn = sum(p.numel() for p in l.ffn.parameters())
        norms = sum(p.numel() for m in [l.norm1, l.norm2] for p in m.parameters())
        enc_layers.append({"self_attn": self_attn, "ffn": ffn, "total": self_attn + ffn + norms})

    dec_layers = []
    for i in range(n_dec):
        l = dummy.decoder.layers[i]
        self_attn = sum(p.numel() for p in l.self_attn.parameters())
        cross_attn = sum(p.numel() for p in l.cross_attn.parameters())
        ffn = sum(p.numel() for p in l.ffn.parameters())
        norms = sum(p.numel() for m in [l.norm1, l.norm2, l.norm3] for p in m.parameters())
        dec_layers.append({"self_attn": self_attn, "cross_attn": cross_attn, "ffn": ffn, "total": self_attn + cross_attn + ffn + norms})

    result = {
        "embedding": sum(p.numel() for p in dummy.embedding.parameters()),
        "positional": sum(p.numel() for p in dummy.pos_encoding.parameters()),
        "encoder": enc_layers,
        "decoder": dec_layers,
        "output_proj": sum(p.numel() for p in dummy.output_proj.parameters()),
        "total": sum(p.numel() for p in dummy.parameters()),
    }
    _ARCH_PARAMS_CACHE[cfg_id] = result
    return result


def _load_model(config_id: str, run_id: int):
    model, config, results = load_run(config_id, run_id, TransformerSeq2Seq)
    tokenizer = CharTokenizer(config)
    model.eval()
    _model_cache["model"] = model
    _model_cache["config"] = config
    _model_cache["tokenizer"] = tokenizer
    _selected["config_id"] = config_id
    _selected["run_id"] = run_id


def _get_model():
    if _model_cache["model"] is None:
        # Auto-load best on first call
        configs = _list_configs()
        if not configs:
            return None
        best = max(configs, key=lambda c: c["metrics"].get("val_seq_acc", 0))
        _load_model(best["config_id"], best["best_run_id"])
    return _model_cache


def _list_configs() -> list[dict]:
    models_dir = MODELS_DIR
    if not models_dir.exists():
        return []
    configs = []
    for d in sorted(models_dir.iterdir()):
        if not d.is_dir() or not d.name.startswith("cfg_"):
            continue
        config_path = d / "config.json"
        if not config_path.exists():
            continue
        with open(config_path) as f:
            cfg_dict = json.load(f)
        runs = []
        for rd in sorted(d.iterdir()):
            if not rd.is_dir() or not rd.name.startswith("run_"):
                continue
            try:
                rid = int(rd.name.split("_")[1])
            except (IndexError, ValueError):
                continue
            results_path = rd / "results.json"
            metrics = {}
            if results_path.exists():
                with open(results_path) as f:
                    rdata = json.load(f)
                metrics = rdata.get("metrics", {})
            runs.append({"run_id": rid, "metrics": metrics})
        if not runs:
            continue

        best_run = max(runs, key=lambda r: r["metrics"].get("val_seq_acc", 0))
        real = _compute_real_params(cfg_dict)
        configs.append({
            "config_id": d.name,
            "config": cfg_dict,
            "params_estimate": real["total"],
            "best_run_id": best_run["run_id"],
            "metrics": best_run["metrics"],
        })
    return configs


# ── Endpoints ──


@app.get("/", response_class=HTMLResponse)
async def index():
    html = (BASE / "templates" / "index.html").read_text()
    return HTMLResponse(html)


@app.get("/api/configs")
async def api_configs():
    return JSONResponse(_list_configs())


@app.get("/api/runs")
async def api_runs():
    return JSONResponse(list_runs(MODELS_DIR))


@app.get("/api/runs/best")
async def api_best():
    configs = _list_configs()
    if not configs:
        return JSONResponse({"error": "no models found"}, status_code=404)
    best = max(configs, key=lambda c: c["metrics"].get("val_seq_acc", 0))
    return JSONResponse({
        "config_id": best["config_id"],
        "run_id": best["best_run_id"],
        "metrics": best["metrics"],
    })


class SelectRequest(BaseModel):
    config_id: str
    run_id: int | None = None


@app.post("/api/select")
async def api_select(req: SelectRequest):
    if req.run_id is None:
        # Si run_id non fourni, prendre le best_run de cette config
        configs = _list_configs()
        match = [c for c in configs if c["config_id"] == req.config_id]
        if not match:
            return JSONResponse({"error": "config not found"}, status_code=404)
        req.run_id = match[0]["best_run_id"]
    try:
        _load_model(req.config_id, req.run_id)
        return JSONResponse({"config_id": req.config_id, "run_id": req.run_id, "status": "loaded"})
    except Exception as e:
        return JSONResponse({"error": str(e)}, status_code=500)


class PredictRequest(BaseModel):
    expr: str
    max_len: int | None = 10


@app.post("/api/predict")
async def api_predict(req: PredictRequest):
    cache = _get_model()
    if cache is None:
        return JSONResponse({"error": "no model loaded"}, status_code=503)
    pred = predict(cache["model"], cache["tokenizer"], req.expr, req.max_len)
    return JSONResponse({"expr": req.expr, "prediction": pred})


class ArchitectureRequest(BaseModel):
    config_id: str
    run_id: int | None = None


@app.post("/api/architecture")
async def api_architecture(req: ArchitectureRequest):
    configs = _list_configs()
    match = [c for c in configs if c["config_id"] == req.config_id]
    if not match:
        return JSONResponse({"error": "config not found"}, status_code=404)
    c = match[0]
    d = c["config"]
    params = _compute_real_params(d)
    return JSONResponse({
        "config_id": req.config_id,
        "config": d,
        "params": params,
        "n_layers": d["n_encoder_layers"],
        "n_decoder_layers": d["n_decoder_layers"],
        "n_heads": d["n_heads"],
    })


class AttentionRequest(BaseModel):
    expr: str
    max_len: int | None = 10


@app.post("/api/attention")
async def api_attention(req: AttentionRequest):
    cache = _get_model()
    if cache is None:
        return JSONResponse({"error": "no model loaded"}, status_code=503)
    attn = get_attention(cache["model"], cache["tokenizer"], req.expr, req.max_len)

    n_layers, n_heads = attn["encoder"].shape[0], attn["encoder"].shape[1]

    return JSONResponse({
        "src_tokens": attn["src_tokens"],
        "tgt_tokens": attn["tgt_tokens"],
        "n_layers": n_layers,
        "n_heads": n_heads,
        "encoder": attn["encoder"].tolist(),
        "decoder_self": attn["decoder_self"].tolist(),
        "decoder_cross": attn["decoder_cross"].tolist(),
    })