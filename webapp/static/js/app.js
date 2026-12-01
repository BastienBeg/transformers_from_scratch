/* ── Etat global ── */

var cachedAttention = null;
var currentLayer = -1;
var currentHead = 0;
var selectedConfig = null;
var VALID_CHARS = /^[0-9+\-=]+$/;


/* ── Modeles / Configs ── */

function loadConfigs() {
  fetch("/api/configs")
    .then(function(r) { return r.json(); })
    .then(function(configs) {
      var tbody = document.getElementById("config-tbody");
      tbody.innerHTML = "";
      configs.forEach(function(c) {
        var acc = c.metrics.val_seq_acc;
        var accPct = acc != null ? (acc * 100).toFixed(1) : "?";
        var accClass = acc != null ? (acc >= 0.9 ? "good" : acc >= 0.5 ? "ok" : "bad") : "";
        var params = c.params_estimate < 1000 ? c.params_estimate + "" : (c.params_estimate / 1000).toFixed(1) + "k";

        var tr = document.createElement("tr");
        if (selectedConfig && selectedConfig.config_id === c.config_id) {
          tr.className = "active";
        }
        tr.innerHTML =
          "<td>" + c.config_id + "</td>" +
          "<td>" + c.config.num_digits + " digits</td>" +
          "<td>" + c.config.d_model + "</td>" +
          "<td>" + c.config.n_encoder_layers + "+" + c.config.n_decoder_layers + "</td>" +
          "<td>" + c.config.n_heads + "</td>" +
          "<td>" + params + "</td>" +
          "<td class='metric-val " + accClass + "'>" + accPct + "%</td>" +
          "<td><button class='select-btn' data-cid='" + c.config_id + "' data-rid='" + c.best_run_id + "'>Sélectionner</button></td>";
        tbody.appendChild(tr);
      });

      // Click handlers for select buttons
      tbody.querySelectorAll(".select-btn").forEach(function(btn) {
        btn.addEventListener("click", function() {
          selectModel(this.dataset.cid, parseInt(this.dataset.rid));
        });
      });

      // Auto-select first if nothing selected
      if (!selectedConfig && configs.length > 0) {
        selectModel(configs[0].config_id, configs[0].best_run_id);
      }
    })
    .catch(function() {
      document.getElementById("model-indicator").innerHTML = '<span class="error">Erreur de chargement des modèles</span>';
    });
}

function selectModel(configId, runId) {
  var btn = document.querySelector(".select-btn[data-cid='" + configId + "']");
  if (btn) btn.disabled = true;
  document.getElementById("model-indicator").innerHTML = "Chargement...";

  fetch("/api/select", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ config_id: configId, run_id: runId }),
  })
    .then(function(r) { return r.json(); })
.then(function(data) {
        if (data.error) throw new Error(data.error);
        selectedConfig = { config_id: configId, run_id: runId };
        document.getElementById("model-indicator").innerHTML =
          '<span class="badge">actif</span> ' + configId + '/run_' + String(runId).padStart(3, "0");

        // Draw architecture diagram
        loadArchitecture(configId, runId);

        // Update table active row
      document.querySelectorAll("#config-tbody tr").forEach(function(tr) { tr.classList.remove("active"); });
      var activeBtn = document.querySelector(".select-btn[data-cid='" + configId + "']");
      if (activeBtn) {
        activeBtn.closest("tr").classList.add("active");
        activeBtn.disabled = true;
      }
      // Re-enable other buttons
      document.querySelectorAll(".select-btn").forEach(function(b) { b.disabled = false; });
    })
    .catch(function(e) {
      document.getElementById("model-indicator").innerHTML = '<span class="error">Erreur: ' + e.message + '</span>';
      if (btn) btn.disabled = false;
    });
}


/* ── Validation playground ── */

function validateExpr(expr) {
  if (!expr) return "Saisis une expression";
  if (!expr.endsWith("=")) return "L'expression doit se terminer par =";
  if (!VALID_CHARS.test(expr)) return "Caractères autorisés : 0-9, +, -, =";
  // Compter le nombre de chiffres
  var parts = expr.slice(0, -1).split(/[+\-]/);
  if (parts.length > 2) return "Une seule opération à la fois";
  if (parts.length === 2) {
    if (parts[0].length > 3 || parts[1].length > 3) return "Maximum 3 chiffres par opérande";
  }
  return null;
}


/* ── Prediction ── */

function predict() {
  var input = document.getElementById("expr-input");
  var btn = document.getElementById("predict-btn");
  var result = document.getElementById("prediction-result");
  var expr = input.value.trim();

  var err = validateExpr(expr);
  if (err) {
    result.innerHTML = '<span class="validation-error">' + err + '</span>';
    return;
  }

  btn.disabled = true;
  result.innerHTML = "Calcul en cours...";

  fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ expr: expr }),
  })
    .then(function(r) { return r.json(); })
    .then(function(data) {
      if (data.error) {
        result.innerHTML = '<span class="wrong">' + data.error + "</span>";
        return;
      }
      var verification = "";
      try {
        var evalStr = expr.slice(0, -1);
        var expected = String(Function('"use strict"; return (' + evalStr + ")")());
        verification = data.prediction === expected
          ? '<span class="correct">OK</span>'
          : '<span class="wrong">attendu ' + expected + "</span>";
      } catch (_) {}
      result.innerHTML =
        '<span class="expr">' + data.expr + "</span>" +
        '<span class="arrow">&rarr;</span>' +
        '<span class="result">' + data.prediction + "</span> " +
        verification;
    })
    .catch(function(e) {
      result.innerHTML = '<span class="wrong">Erreur: ' + e.message + "</span>";
    })
    .then(function() {
      btn.disabled = false;
    });
}

function setExample(expr) {
  document.getElementById("expr-input").value = expr;
  predict();
}


/* ── Attention ── */

function loadAttention(expr) {
  var status = document.getElementById("attention-status");
  status.textContent = "Chargement...";
  status.className = "loading";

  fetch("/api/attention", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ expr: expr }),
  })
    .then(function(r) { return r.json(); })
    .then(function(data) {
      if (data.error) throw new Error(data.error);
      cachedAttention = data;
      status.textContent = "";

      var layerSel = document.getElementById("attn-layer");
      var headSel = document.getElementById("attn-head");
      layerSel.innerHTML = "";
      for (var l = 0; l < data.n_layers; l++) {
        var opt = document.createElement("option");
        opt.value = l;
        opt.textContent = "Couche " + l;
        layerSel.appendChild(opt);
      }
      layerSel.value = data.n_layers - 1;
      currentLayer = data.n_layers - 1;

      headSel.innerHTML = "";
      for (var h = 0; h < data.n_heads; h++) {
        var opt = document.createElement("option");
        opt.value = h;
        opt.textContent = "Tête " + h;
        headSel.appendChild(opt);
      }
      headSel.value = 0;
      currentHead = 0;

      renderAttention();
    })
    .catch(function(e) {
      status.textContent = "Erreur: " + e.message;
      status.className = "error";
    });
}

function renderAttention() {
  if (!cachedAttention) return;
  var data = cachedAttention;
  var l = currentLayer;
  var h = currentHead;

  drawHeatmap(
    document.getElementById("canvas-encoder"),
    data.encoder[l][h], data.src_tokens, data.src_tokens,
    "Self-attention de l'encodeur (couche " + l + ", tête " + h + ")"
  );

  drawFlow(
    document.getElementById("canvas-flow"),
    data.decoder_cross[l][h], data.src_tokens, data.tgt_tokens, l, h
  );
}

function onLayerChange() {
  currentLayer = parseInt(document.getElementById("attn-layer").value);
  renderAttention();
}

function onHeadChange() {
  currentHead = parseInt(document.getElementById("attn-head").value);
  renderAttention();
}

function loadAttentionExample(expr) {
  document.getElementById("attn-expr-input").value = expr;
  loadAttention(expr);
}


/* ── Initialisation ── */

document.addEventListener("DOMContentLoaded", function() {
  loadConfigs();

  // Prediction
  document.getElementById("predict-btn").addEventListener("click", predict);
  document.getElementById("expr-input").addEventListener("keydown", function(e) {
    if (e.key === "Enter") predict();
  });

  // Attention
  document.getElementById("attn-load-btn").addEventListener("click", function() {
    var expr = document.getElementById("attn-expr-input").value.trim();
    if (expr) loadAttention(expr);
  });
  document.getElementById("attn-expr-input").addEventListener("keydown", function(e) {
    if (e.key === "Enter") {
      var expr = document.getElementById("attn-expr-input").value.trim();
      if (expr) loadAttention(expr);
    }
  });
  document.getElementById("attn-layer").addEventListener("change", onLayerChange);
  document.getElementById("attn-head").addEventListener("change", onHeadChange);
});