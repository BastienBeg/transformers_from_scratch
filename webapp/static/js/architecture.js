var arch = { data: null, tooltipEl: null, attentionExpr: null };
var cors = {};

function initArch() {
  arch.tooltipEl = document.getElementById("arch-tooltip");
  document.addEventListener("mousemove", function(e) {
    if (arch.tooltipEl && arch.tooltipEl.classList.contains("visible")) {
      arch.tooltipEl.style.left = (e.clientX + 14) + "px";
      arch.tooltipEl.style.top = (e.clientY - 10) + "px";
    }
  });
  window.addEventListener("scroll", function() {
    if (arch.tooltipEl) arch.tooltipEl.classList.remove("visible");
  });
}

function loadArchitecture(configId, runId) {
  fetch("/api/architecture", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ config_id: configId, run_id: runId }),
  })
    .then(function(r) { return r.json(); })
    .then(function(data) {
      if (data.error) throw new Error(data.error);
      arch.data = data;
      drawArchitecture();
      var expr = document.getElementById("attn-expr-input").value || "199+1=";
      loadAttention(expr);
    })
    .catch(function(e) {
      console.error("Architecture load error:", e.message);
    });
}

function drawArchitecture() {
  var data = arch.data;
  if (!data) return;

  var svg = document.getElementById("arch-svg");
  if (!svg) return;

  var cfg = data.config;
  var params = data.params;
  var nEnc = data.n_layers;
  var nDec = data.n_decoder_layers;
  var h = data.n_heads;
  var dm = cfg.d_model;
  var dff = cfg.d_ff;

  document.getElementById("arch-dmodel").textContent = dm;
  document.getElementById("arch-heads").textContent = h;
  document.getElementById("arch-ff").textContent = dff;
  document.getElementById("arch-params").textContent = (params.total / 1000).toFixed(1);

  // Layout constants
  var BLOCK_W = 260, BLOCK_H = 52, GAP_Y = 26;
  var ENC_X = 40, DEC_X = 460, BUS_X = 380;
  var MARGIN_BOTTOM = 20;

  var maxVis = 4;
  var visEnc = Math.min(nEnc, maxVis);
  var visDec = Math.min(nDec, maxVis);

  // Top-anchored row layout
  var maxRow = Math.max(2 + visEnc, 3 + visDec);
  var LABEL_Y = 16, TOP_GAP = 28;
  var contentTop = LABEL_Y + TOP_GAP;
  function rowY(r) { return contentTop + (maxRow - r) * (BLOCK_H + GAP_Y); }
  var H = contentTop + maxRow * (BLOCK_H + GAP_Y) + BLOCK_H + MARGIN_BOTTOM;

  svg.setAttribute("viewBox", "0 0 800 " + H);
  svg.innerHTML = "";

  // Helpers
  function rrect(x, y, w, h, r, fill, stroke, sw) {
    var el = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    el.setAttribute("x", x); el.setAttribute("y", y);
    el.setAttribute("width", w); el.setAttribute("height", h);
    el.setAttribute("rx", r); el.setAttribute("ry", r);
    if (fill) el.setAttribute("fill", fill);
    if (stroke) el.setAttribute("stroke", stroke);
    if (sw) el.setAttribute("stroke-width", sw);
    return el;
  }

  function txt(x, y, str, sz, fill, anchor, bld) {
    var el = document.createElementNS("http://www.w3.org/2000/svg", "text");
    el.setAttribute("x", x); el.setAttribute("y", y);
    el.setAttribute("font-size", sz);
    el.setAttribute("fill", fill || "#1a1a2e");
    el.setAttribute("text-anchor", anchor || "middle");
    el.setAttribute("dominant-baseline", "middle");
    el.setAttribute("font-weight", bld || "normal");
    el.textContent = str;
    return el;
  }

  function grp() { return document.createElementNS("http://www.w3.org/2000/svg", "g"); }

  function arrow(x1, y1, x2, y2, color) {
    var g = grp();
    var dx = x2 - x1, dy = y2 - y1;
    var len = Math.sqrt(dx * dx + dy * dy);
    if (len < 1) return g;
    var ux = dx / len, uy = dy / len;
    var headLen = 8, halfW = 4;
    var sx = x2 - ux * headLen, sy = y2 - uy * headLen;
    var lineEl = document.createElementNS("http://www.w3.org/2000/svg", "line");
    lineEl.setAttribute("x1", x1); lineEl.setAttribute("y1", y1);
    lineEl.setAttribute("x2", sx); lineEl.setAttribute("y2", sy);
    lineEl.setAttribute("stroke", color || "#6366f1");
    lineEl.setAttribute("stroke-width", "1.8");
    lineEl.setAttribute("stroke-linecap", "round");
    g.appendChild(lineEl);
    var ax = sx, ay = sy;
    var p1 = (ax - uy * halfW) + "," + (ay + ux * halfW);
    var p2 = (ax + uy * halfW) + "," + (ay - ux * halfW);
    var poly = document.createElementNS("http://www.w3.org/2000/svg", "polygon");
    poly.setAttribute("points", x2 + "," + y2 + " " + p1 + " " + p2);
    poly.setAttribute("fill", color || "#6366f1");
    g.appendChild(poly);
    return g;
  }

  function crossPath(points, color) {
    var g = grp();
    if (points.length < 4) return g;
    var d = "M " + points[0] + " " + points[1];
    for (var i = 2; i < points.length; i += 2) {
      if (points[i] === points[i-2]) d += " V " + points[i+1];
      else d += " H " + points[i];
    }
    var path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    path.setAttribute("d", d);
    path.setAttribute("fill", "none");
    path.setAttribute("stroke", color || "#f59e0b");
    path.setAttribute("stroke-width", "2");
    path.setAttribute("stroke-linejoin", "round");
    path.setAttribute("stroke-linecap", "round");
    g.appendChild(path);
    return g;
  }

  function block(x, y, w, h, title, sub, fill, delay, info) {
    var g = grp();
    g.setAttribute("class", "arch-block enter");
    g.style.animationDelay = delay + "s";
    g.appendChild(rrect(x, y, w, h, 6, fill, "rgba(255,255,255,0.15)", 1));
    var tsz = 13;
    var tit = txt(x + w/2, y + h/2 - 6, title, tsz + "px", "#fff", "middle", "bold");
    g.appendChild(tit);
    if (sub) {
      var ssz = 10;
      var subt = txt(x + w/2, y + h/2 + 11, sub, ssz + "px", "rgba(255,255,255,0.75)", "middle");
      g.appendChild(subt);
    }
    if (info) {
      g.addEventListener("mouseenter", function() { showTooltip(info[0], info[1]); });
      g.addEventListener("mouseleave", hideTooltip);
    }
    if (info && info[2] !== undefined) {
      g.setAttribute("data-layer", info[2]);
      g.addEventListener("click", function() { clickLayer(parseInt(this.getAttribute("data-layer"))); });
    }
    return g;
  }

  function chip(x, y, w, h, textVal, delay) {
    var g = grp();
    g.setAttribute("class", "arch-block enter");
    g.style.animationDelay = delay + "s";
    g.appendChild(rrect(x, y, w, h, 4, "#2d2a5e", "#6366f1", 1));
    g.appendChild(txt(x + w/2, y + h/2, textVal, "12px", "#e0e0f0", "middle"));
    return g;
  }

  function showTooltip(title, detail) {
    if (!arch.tooltipEl) return;
    arch.tooltipEl.querySelector(".tt-title").textContent = title;
    arch.tooltipEl.querySelector(".tt-detail").textContent = detail || "";
    arch.tooltipEl.classList.add("visible");
  }

  function hideTooltip() {
    if (arch.tooltipEl) arch.tooltipEl.classList.remove("visible");
  }

  function clickLayer(layerIdx) {
    var expr = document.getElementById("attn-expr-input").value || "199+1=";
    if (arch.attentionExpr !== expr) {
      loadAttention(expr);
    }
    var check = setInterval(function() {
      if (cachedAttention) {
        clearInterval(check);
        var sel = document.getElementById("attn-layer");
        if (sel && layerIdx < sel.options.length) {
          sel.value = layerIdx;
          onLayerChange();
        }
        var sec = document.getElementById("attention-section");
        if (sec) sec.scrollIntoView({ behavior: "smooth" });
      }
    }, 100);
  }

  // ── Column labels ──
  svg.appendChild(txt(ENC_X + BLOCK_W/2, LABEL_Y, "Encodeur", "11px", "#6b7280", "middle", "bold"));
  svg.appendChild(txt(DEC_X + BLOCK_W/2, LABEL_Y, "Décodeur", "11px", "#6b7280", "middle", "bold"));

  // ── Row 0: tokens (centered) ──
  var chipW = 24, chipH = 20, chipGap = 3;
  var srcTokens = ["1","9","9","+","1","="];
  var tgtTokens = ["=", "0", "0", "2"];  // "=" + "002" (200 en LSB)

  function centerChips(colX, n) {
    var total = n * chipW + (n - 1) * chipGap;
    return colX + (BLOCK_W - total) / 2;
  }

  var srcRowX = centerChips(ENC_X, srcTokens.length);
  var tgtRowX = centerChips(DEC_X, tgtTokens.length);
  srcTokens.forEach(function(t, i) {
    svg.appendChild(chip(srcRowX + i * (chipW + chipGap), rowY(0), chipW, chipH, t, 0.05 + i*0.03));
  });
  tgtTokens.forEach(function(t, i) {
    svg.appendChild(chip(tgtRowX + i * (chipW + chipGap), rowY(0), chipW, chipH, t, 0.05 + i*0.03));
  });
  // Captions under each token row
  svg.appendChild(txt(ENC_X + BLOCK_W/2, rowY(0) + chipH + 6, "séquence source", "9px", "#9ca3af", "middle"));
  svg.appendChild(txt(DEC_X + BLOCK_W/2, rowY(0) + chipH + 6, "cible décalée (LSB d'abord) \u2192 200", "9px", "#9ca3af", "middle"));

  // ── Row 1: embedding ──
  var embInfo = ["Embedding + Positional", "Poids partagés. " + params.embedding + " + " + params.positional + " params"];
  svg.appendChild(block(ENC_X, rowY(1), BLOCK_W, BLOCK_H, "Embedding + Pos", "poids partagés", "#374151", 0.3, embInfo));
  svg.appendChild(block(DEC_X, rowY(1), BLOCK_W, BLOCK_H, "Embedding + Pos", "poids partagés", "#374151", 0.3, embInfo));

  var vArrowsEnc = [];
  var vArrowsDec = [];

  function addVArrow(x, y1, y2) {
    vArrowsEnc.push({x: x, y1: y1, y2: y2});
  }

  addVArrow(ENC_X + BLOCK_W/2, rowY(0), rowY(1) + BLOCK_H);
  vArrowsDec.push({x: DEC_X + BLOCK_W/2, y1: rowY(0), y2: rowY(1) + BLOCK_H});

  // ── Encoder layers ──
  function encLayerY(i) { return rowY(2 + i); }
  var encIdxList = [];
  for (var ei = 0; ei < visEnc; ei++) {
    var idx = ei;
    if (ei === visEnc - 1 && nEnc > maxVis) idx = nEnc - 1;
    encIdxList.push(idx);
    var ly = encLayerY(ei);
    var p = params.encoder[idx];
    var info = ["Couche de l'encodeur " + (idx+1), p.total + " params. Self-attn: " + p.self_attn + ", FFN: " + p.ffn, idx];
    svg.appendChild(block(ENC_X, ly, BLOCK_W, BLOCK_H, "Self-Attn -> FFN", h + " têtes → FFN " + dff, "#6366f1", 0.5 + ei*0.08, info));
    var rLow = (ei === 0) ? 1 : (1 + ei);
    var rHigh = 2 + ei;
    addVArrow(ENC_X + BLOCK_W/2, rowY(rLow), rowY(rHigh) + BLOCK_H);
  }
  if (nEnc > maxVis) {
    var py = encLayerY(visEnc - 1);
    var pillG = grp();
    pillG.setAttribute("class", "arch-block enter");
    pillG.style.animationDelay = "0.8s";
    pillG.appendChild(rrect(ENC_X + BLOCK_W/2 - 90, py + BLOCK_H + 4, 180, 18, 9, "none", "#c7d2fe", 1));
    pillG.appendChild(txt(ENC_X + BLOCK_W/2, py + BLOCK_H + 13, "... " + (nEnc - 2) + " couches masquees", "9px", "#6366f1", "middle"));
    svg.appendChild(pillG);
  }

  // Memory block
  var memY = rowY(2 + visEnc);
  var memInfo = ["Sortie encodeur (memory)", "Forme: (B, S, " + dm + "). Transmise au décodeur en K, V"];
  svg.appendChild(block(ENC_X, memY, BLOCK_W, BLOCK_H, "Memory (sortie)", "K, V pour le décodeur", "#f59e0b", 0.7, memInfo));
  addVArrow(ENC_X + BLOCK_W/2, rowY(1 + visEnc), rowY(2 + visEnc) + BLOCK_H);

  // ── Decoder layers ──
  function decLayerY(i) { return rowY(2 + i); }
  for (var di = 0; di < visDec; di++) {
    var idx2 = di;
    if (di === visDec - 1 && nDec > maxVis) idx2 = nDec - 1;
    var ly2 = decLayerY(di);
    var p2 = params.decoder[idx2];
    var info2 = ["Couche du décodeur " + (idx2+1), p2.total + " params", idx2];
    svg.appendChild(block(DEC_X, ly2, BLOCK_W, BLOCK_H, "Self+Cross -> FFN", h + " têtes → cross → FFN " + dff, "#10b981", 0.55 + di*0.08, info2));
    var rLow = (di === 0) ? 1 : (1 + di);
    var rHigh = 2 + di;
    vArrowsDec.push({x: DEC_X + BLOCK_W/2, y1: rowY(rLow), y2: rowY(rHigh) + BLOCK_H});
  }
  if (nDec > maxVis) {
    var py2 = decLayerY(visDec - 1);
    var pillG2 = grp();
    pillG2.setAttribute("class", "arch-block enter");
    pillG2.style.animationDelay = "0.85s";
    pillG2.appendChild(rrect(DEC_X + BLOCK_W/2 - 90, py2 + BLOCK_H + 4, 180, 18, 9, "none", "#a7f3d0", 1));
    pillG2.appendChild(txt(DEC_X + BLOCK_W/2, py2 + BLOCK_H + 13, "... " + (nDec - 2) + " couches masquees", "9px", "#059669", "middle"));
    svg.appendChild(pillG2);
  }

  // Linear + Softmax
  var linY = rowY(2 + visDec);
  var linInfo = ["Linear + Softmax", "d_model -> vocabulaire (14 tokens). " + params.output_proj + " params"];
  svg.appendChild(block(DEC_X, linY, BLOCK_W, BLOCK_H, "Linear + Softmax", "14 tokens sortie", "#374151", 0.9, linInfo));
  vArrowsDec.push({x: DEC_X + BLOCK_W/2, y1: rowY(1 + visDec), y2: rowY(2 + visDec) + BLOCK_H});

  // ── Option B: Token predit (labeled) + boucle autoregressive ──
  var predY = rowY(3 + visDec);
  var predG = grp();
  predG.setAttribute("class", "arch-block enter");
  predG.style.animationDelay = "1.0s";
  // Token chip with label
  predG.appendChild(rrect(DEC_X + BLOCK_W/2 - 14, predY, 28, 22, 4, "#374151", "#6b7280", 1));
  predG.appendChild(txt(DEC_X + BLOCK_W/2, predY + 11, "2", "13px", "#e0e0f0", "middle", "bold"));
  // Label to the left of the chip (right side is reserved for the loop)
  predG.appendChild(txt(DEC_X + BLOCK_W/2 - 20, predY + 11, "token prédit", "9px", "#9ca3af", "end"));
  svg.appendChild(predG);
  // Arrow from Linear to this token
  vArrowsDec.push({x: DEC_X + BLOCK_W/2, y1: rowY(2 + visDec), y2: predY + 22});

  // ── Autoregressive loop : token predit reinjecte vers les jetons d'entree ──
  var chipRight = DEC_X + BLOCK_W/2 + 14;
  var predMidY = predY + 11;
  var tokenMidY = rowY(0) + chipH / 2;
  var loopRightX = DEC_X + BLOCK_W + 42;         // marge droite (hors blocs)
  var lastTokRight = tgtRowX + tgtTokens.length * (chipW + chipGap) - chipGap;
  var arrowTipX = lastTokRight + 2;              // pointe a gauche, dans le dernier jeton
  var arrowBaseX = arrowTipX + 7;
  var loopG = grp();
  loopG.setAttribute("class", "arch-block enter");
  loopG.style.animationDelay = "1.1s";
  var loopP = document.createElementNS("http://www.w3.org/2000/svg", "path");
  loopP.setAttribute("d", "M " + chipRight + " " + predMidY +
                          " H " + loopRightX +
                          " V " + tokenMidY +
                          " H " + arrowBaseX);
  loopP.setAttribute("fill", "none");
  loopP.setAttribute("stroke", "#6366f1");
  loopP.setAttribute("stroke-width", "1.4");
  loopP.setAttribute("stroke-dasharray", "5 4");
  loopP.setAttribute("stroke-linecap", "round");
  loopP.setAttribute("stroke-linejoin", "round");
  loopG.appendChild(loopP);
  // Tete de fleche pointant vers la gauche (dans le dernier jeton d'entree)
  var aPoly = document.createElementNS("http://www.w3.org/2000/svg", "polygon");
  aPoly.setAttribute("points",
    arrowTipX + "," + tokenMidY + " " +
    arrowBaseX + "," + (tokenMidY - 4) + " " +
    arrowBaseX + "," + (tokenMidY + 4));
  aPoly.setAttribute("fill", "#6366f1");
  loopG.appendChild(aPoly);
  // Etiquette au-dessus du segment haut
  loopG.appendChild(txt((chipRight + loopRightX) / 2, predMidY - 7, "réinjection", "9px", "#6366f1", "middle"));
  svg.appendChild(loopG);

  // ── Draw vertical arrows ──
  vArrowsEnc.forEach(function(a) {
    svg.appendChild(arrow(a.x, a.y1, a.x, a.y2, "#9ca3af"));
  });
  vArrowsDec.forEach(function(a) {
    svg.appendChild(arrow(a.x, a.y1, a.x, a.y2, "#9ca3af"));
  });

  // ── Cross-attention ──
  var memEdgeX = ENC_X + BLOCK_W + 4;
  var memCY = memY + BLOCK_H / 2;
  var busBottom = decLayerY(0) + BLOCK_H / 2;
  var crossG = grp();
  crossG.setAttribute("class", "arch-block enter");
  crossG.style.animationDelay = "0.9s";

  var cp = crossPath([memEdgeX, memCY, BUS_X, memCY, BUS_X, busBottom], "#f59e0b");
  crossG.appendChild(cp);

  var visDec2 = Math.min(nDec, maxVis);
  for (var ci = 0; ci < visDec2; ci++) {
    var idx3 = ci;
    if (ci === visDec2 - 1 && nDec > maxVis) idx3 = nDec - 1;
    var ly3 = decLayerY(ci) + BLOCK_H / 2;
    var branchG = grp();
    var hl = 8, hw = 4;
    var branchEndX = DEC_X + 4 - hl;
    var branchPath = crossPath([BUS_X, ly3, branchEndX, ly3], "#f59e0b");
    branchG.appendChild(branchPath);
    var headX = DEC_X + 4, headY = ly3;
    var dx2 = -1, dy2 = 0;
    var sX2 = branchEndX, sY2 = headY;
    var p1x = (sX2 - dy2 * hw), p1y = (sY2 + dx2 * hw);
    var p2x = (sX2 + dy2 * hw), p2y = (sY2 - dx2 * hw);
    var poly = document.createElementNS("http://www.w3.org/2000/svg", "polygon");
    poly.setAttribute("points", headX + "," + headY + " " + p1x + "," + p1y + " " + p2x + "," + p2y);
    poly.setAttribute("fill", "#f59e0b");
    branchG.appendChild(poly);
    var etiq = document.createElementNS("http://www.w3.org/2000/svg", "text");
    etiq.setAttribute("x", BUS_X + 4); etiq.setAttribute("y", ly3 - 12);
    etiq.setAttribute("font-size", "8px"); etiq.setAttribute("fill", "#f59e0b");
    etiq.setAttribute("font-weight", "bold");
    etiq.textContent = "K, V";
    branchG.appendChild(etiq);
    crossG.appendChild(branchG);
  }

  // Animated dots
  var branchStop = DEC_X + 4 - 8;
  for (var ci = 0; ci < Math.min(nDec, maxVis); ci++) {
    var layerCtrY = decLayerY(ci) + BLOCK_H / 2;
    var dot = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    dot.setAttribute("r", "3.5");
    dot.setAttribute("fill", "#f59e0b");
    dot.setAttribute("opacity", "0.85");
    var anim = document.createElementNS("http://www.w3.org/2000/svg", "animateMotion");
    anim.setAttribute("dur", "2.8s");
    anim.setAttribute("repeatCount", "indefinite");
    anim.setAttribute("path", "M " + memEdgeX + " " + memCY + " H " + BUS_X + " V " + layerCtrY + " H " + branchStop);
    dot.appendChild(anim);
    crossG.appendChild(dot);
  }

  svg.appendChild(crossG);
}