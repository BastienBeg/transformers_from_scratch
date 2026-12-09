let cachedAttention = null;
let attentionRequest = null;
let predictionRequest = null;
let officialModel = null;
let activeModel = null;
let modelChanging = false;

async function requestJSON(url, body) {
  const response = await fetch(url, body === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await response.json();
  if (!response.ok) {
    throw new Error(typeof data.detail === "string" ? data.detail : "Vérifie la saisie et réessaie.");
  }
  return data;
}

function formatPercent(value) {
  return new Intl.NumberFormat("fr-FR", { style: "percent", maximumFractionDigits: 2 }).format(value);
}

function modelKey(model) {
  return model.config_id + "/run_" + String(model.run_id).padStart(3, "0");
}

async function refreshModels() {
  const runs = await requestJSON("/api/runs");
  if (modelChanging) return;
  const select = document.getElementById("model-select");
  select.replaceChildren();
  for (const [config_id, run_id] of runs) {
    const key = modelKey({ config_id, run_id });
    select.add(new Option(key === modelKey(officialModel) ? "Modèle Démo" : key, key));
  }
  select.value = modelKey(activeModel);
  if (!select.value) {
    select.value = modelKey(officialModel);
    await selectModel(select.value);
  }
  document.getElementById("model-picker").hidden = runs.length <= 1;
}

async function showModel(model) {
  activeModel = { config_id: model.config_id, run_id: model.run_id };
  predictionRequest = attentionRequest = null;
  cachedAttention = null;
  document.getElementById("prediction-result").hidden = true;
  document.getElementById("attention-section").hidden = true;
  const test = model.metrics.test;
  document.getElementById("model-indicator").textContent =
    formatPercent(test.correct / test.total) + " de réponses exactes sur " +
    test.total.toLocaleString("fr-FR") + " opérations de test";
  await loadArchitecture(model.config_id, model.run_id);
  await loadAttention(document.getElementById("attn-expr-input").value);
}

async function selectModel(key) {
  const select = document.getElementById("model-select");
  const predictButton = document.getElementById("predict-btn");
  const [config_id, run] = key.split("/run_");
  modelChanging = select.disabled = predictButton.disabled = true;
  try {
    const model = await requestJSON("/api/select", { config_id, run_id: Number(run) });
    await showModel(model);
  } catch (error) {
    document.getElementById("model-indicator").textContent = error.message;
    select.value = modelKey(activeModel);
  } finally {
    modelChanging = select.disabled = predictButton.disabled = false;
  }
}

async function loadDemo() {
  try {
    officialModel = await requestJSON("/api/runs/best");
    await showModel(officialModel);
    await refreshModels();
  } catch (error) {
    document.getElementById("model-indicator").textContent = error.message;
  }
}

async function predict() {
  const expr = document.getElementById("expr-input").value.trim();
  const button = document.getElementById("predict-btn");
  const result = document.getElementById("prediction-result");
  if (button.disabled || modelChanging) return;
  const request = {};
  predictionRequest = request;
  button.disabled = true;
  result.hidden = false;
  result.classList.remove("error");
  result.textContent = "Génération…";
  try {
    const data = await requestJSON("/api/predict", { expr, ...activeModel });
    if (predictionRequest !== request) return;
    const output = document.createElement("strong");
    output.className = "result";
    output.textContent = data.prediction || "Réponse vide";
    result.replaceChildren(output);
    if (!data.terminated || data.matches_claim !== null) {
      const status = document.createElement("span");
      status.className = data.terminated && data.matches_claim ? "correct" : "wrong";
      if (!data.terminated) status.textContent = "Génération incomplète";
      else status.textContent = data.matches_claim ? "La réponse proposée concorde" : "La réponse proposée diffère";
      result.append(status);
    }
  } catch (error) {
    if (predictionRequest !== request) return;
    result.classList.add("error");
    result.textContent = error.message;
  } finally {
    if (predictionRequest === request) button.disabled = modelChanging;
  }
}

function fillOptions(select, count, label) {
  select.replaceChildren();
  for (let index = 0; index < count; index++) {
    select.add(new Option(label + " " + (index + 1), index));
  }
}

async function loadAttention(expr, layer = 0) {
  const request = {};
  attentionRequest = request;
  const status = document.getElementById("attention-status");
  const view = document.getElementById("attention-section");
  const layerSelect = document.getElementById("attn-layer");
  const headSelect = document.getElementById("attn-head");
  status.textContent = "Chargement de l’attention…";
  status.className = "status-bar loading";
  view.hidden = true;
  layerSelect.disabled = headSelect.disabled = true;
  try {
    const data = await requestJSON("/api/attention", { expr: expr.trim(), ...activeModel });
    if (attentionRequest !== request) return false;
    cachedAttention = data;
    fillOptions(layerSelect, Math.min(data.n_layers, data.n_decoder_layers), "Couche");
    fillOptions(headSelect, data.n_heads, "Tête");
    layerSelect.value = layer;
    layerSelect.disabled = headSelect.disabled = false;
    status.className = "status-bar";
    status.textContent = "Prédiction · " + (data.prediction || "Réponse vide") +
      (data.terminated ? "" : " · génération incomplète");
    view.hidden = false;
    renderAttention();
    return true;
  } catch (error) {
    if (attentionRequest !== request) return false;
    cachedAttention = null;
    status.textContent = error.message;
    status.className = "status-bar error";
    return false;
  }
}

function renderAttention() {
  if (!cachedAttention) return;
  const data = cachedAttention;
  const layer = Number(document.getElementById("attn-layer").value);
  const head = Number(document.getElementById("attn-head").value);
  drawHeatmap(document.getElementById("canvas-encoder"), data.encoder[layer][head],
    data.src_tokens, data.src_tokens);
  drawFlow(document.getElementById("canvas-flow"), data.decoder_cross[layer][head],
    data.src_tokens, data.output_tokens);
}

document.addEventListener("DOMContentLoaded", () => {
  initArch();
  const exprInput = document.getElementById("expr-input");
  const attentionInput = document.getElementById("attn-expr-input");
  document.getElementById("predict-form").addEventListener("submit", event => {
    event.preventDefault();
    predict();
  });
  document.getElementById("attention-form").addEventListener("submit", event => {
    event.preventDefault();
    loadAttention(attentionInput.value);
  });
  document.querySelectorAll("[data-example]").forEach(button => {
    button.addEventListener("click", () => {
      exprInput.value = button.dataset.example;
      predict();
    });
  });
  document.querySelectorAll("[data-attention]").forEach(button => {
    button.addEventListener("click", () => {
      attentionInput.value = button.dataset.attention;
      loadAttention(attentionInput.value);
    });
  });
  document.getElementById("attn-layer").addEventListener("change", renderAttention);
  document.getElementById("attn-head").addEventListener("change", renderAttention);
  document.getElementById("model-select").addEventListener("change", event => {
    selectModel(event.target.value);
  });
  window.addEventListener("focus", () => {
    if (officialModel && !modelChanging) {
      refreshModels().catch(error => {
        document.getElementById("model-indicator").textContent = error.message;
      });
    }
  });
  loadDemo();
});
