from shutil import copy2, copytree

import pytest
import torch
from fastapi.testclient import TestClient

from src.config import Config
from src.dataset import make_loader, prepare_data
from src.model_utils import RUNS_DIR, load_run, make_model, predict, save_run
from src.tokenizer import Tokenizer
from src.train import train
import webapp.app as demo_app
from webapp.app import DEMO_RUN, app, demo


@pytest.fixture
def client(tmp_path):
    config_id, _ = DEMO_RUN.split("/")
    copytree(RUNS_DIR / DEMO_RUN, tmp_path / DEMO_RUN)
    copy2(RUNS_DIR / config_id / "config.json", tmp_path / config_id / "config.json")
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        with pytest.MonkeyPatch.context() as patch, TestClient(app) as test_client:
            patch.setattr(demo_app, "RUNS_DIR", tmp_path)
            yield test_client
    finally:
        torch.set_num_threads(previous)


def test_demo_uses_official_checkpoint(client):
    info = client.get("/api/runs/best").json()
    assert f'{info["config_id"]}/run_{info["run_id"]:03d}' == DEMO_RUN
    assert info["metrics"]["test"] == {"correct": 870, "total": 881}
    assert client.get("/api/configs").json() == [info]
    arch = client.post("/api/architecture", json={"config_id": info["config_id"]}).json()
    assert (arch["n_layers"], arch["n_decoder_layers"], arch["n_heads"]) == (3, 3, 4)
    assert arch["params"]["total"] == info["params_estimate"] == 254369
    assert len(arch["config"]["vocab"]) == 33
    assert client.post("/api/architecture", json={"config_id": "cfg_00000000"}).status_code == 404


@pytest.mark.parametrize(("suffix", "matches"), [
    ("", None), (" quarante-six", True), (" quarante-sept", False),
])
def test_claim_comparison_matches_python(client, suffix, matches):
    model, tokenizer, _, _ = demo()
    expr = "ONZE plus trente‑cinq egale" + suffix
    expected = predict(model, tokenizer, expr)
    assert client.post("/api/predict", json={"expr": expr}).json() == {
        "expr": expr, "prediction": expected.text, "terminated": expected.terminated,
        "matches_claim": expected.matches_claim,
    }
    assert expected.text == "quarante-six" and expected.terminated
    assert expected.matches_claim is matches


@pytest.mark.parametrize("endpoint", ["predict", "attention"])
def test_invalid_input_has_french_feedback(client, endpoint):
    invalid = client.post(f"/api/{endpoint}", json={"expr": "11 plus trente-cinq égale"})
    assert invalid.status_code == 422
    assert "en lettres" in invalid.json()["detail"]


def test_attention_aligns_prefix_and_output_tokens(client):
    expr = {"expr": "onze plus trente-cinq égale quarante-sept"}
    data = client.post("/api/attention", json=expr).json()
    pred = client.post("/api/predict", json=expr).json()
    assert all(data[field] == pred[field] for field in ("prediction", "terminated", "matches_claim"))
    assert data["src_tokens"] == ["onze", "plus", "trente", "-", "cinq", "égale"]
    assert data["tgt_tokens"] == ["[BOS]", "quarante", "-", "six"]
    assert data["output_tokens"] == ["quarante", "-", "six", "[EOS]"]
    assert torch.tensor(data["encoder"]).shape == (3, 4, 6, 6)
    assert torch.tensor(data["decoder_self"]).shape == (3, 4, 4, 4)
    assert torch.tensor(data["decoder_cross"]).shape == (3, 4, 4, 6)


def test_notebook_run_is_discovered_and_selected(client):
    tokenizer = Tokenizer()
    config = Config.from_tokenizer(
        tokenizer, n_epochs=1, batch_size=8,
    )
    data = prepare_data()
    torch.manual_seed(config.seed)
    model = make_model(config)
    train_loader = make_loader(data.train[:16], tokenizer, config.batch_size, shuffle=True)
    run = train(
        model, train_loader, data.validation[:8], data.test[:8], tokenizer, config,
        directory=demo_app.RUNS_DIR,
    )
    config_id, run_name = run.split("/")
    selection = {"config_id": config_id, "run_id": int(run_name.removeprefix("run_"))}
    model, _, results = load_run(run, tokenizer, demo_app.RUNS_DIR)
    assert [row["epoch"] for row in results["history"]] == [1]
    assert results["metrics"]["best_epoch"] == 1
    score = results["metrics"]["test"]["groups"]["total"]

    runs = client.get("/api/runs").json()
    entry = next(info for info in runs if info[:2] == [config_id, selection["run_id"]])
    assert entry[2]["test"] == score
    assert client.post("/api/select", json=selection).json()["status"] == "loaded"
    architecture = client.post("/api/architecture", json=selection).json()
    assert architecture["n_layers"] == 1 and architecture["n_heads"] == 2

    phrase = "onze plus trente-cinq égale"
    request = {"expr": phrase, **selection}
    pred = client.post("/api/predict", json=request).json()
    attention = client.post("/api/attention", json=request).json()
    assert pred["prediction"] == predict(model, tokenizer, phrase).text
    assert attention["prediction"] == pred["prediction"]
    assert torch.tensor(attention["encoder"]).shape[:2] == (1, 2)
    assert client.post("/api/predict", json={"expr": phrase}).json()["prediction"] == "quarante-six"
    assert client.post("/api/select", json={**selection, "run_id": 99}).status_code == 404


def test_new_run_with_official_config_uses_next_id(client):
    tokenizer = Tokenizer()
    model, config, results = load_run(DEMO_RUN, tokenizer, demo_app.RUNS_DIR)
    config_id, run_id = save_run(
        model, config, results["history"], results["metrics"], base_dir=demo_app.RUNS_DIR,
    )
    assert config_id == DEMO_RUN.split("/")[0]
    assert run_id == 2
    runs = client.get("/api/runs").json()
    assert [row[1] for row in runs if row[0] == config_id] == [1, 2]
