/* ── Heatmap (encoder self-attention) ── */

function drawHeatmap(canvas, matrix, rowLabels, colLabels) {
  var ctx = canvas.getContext("2d");
  var dpr = window.devicePixelRatio || 1;
  var W = Math.max(440, 88 + colLabels.length * 60);
  var H = parseInt(canvas.getAttribute("data-h")) || 300;
  canvas.width = W * dpr;
  canvas.height = H * dpr;
  canvas.style.width = W + "px";
  canvas.style.height = H + "px";
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  var rows = matrix.length;
  var cols = matrix[0].length;
  var padL = 72;
  var padR = 20;
  var padT = 24;
  var padB = 28;

  var cellW = (W - padL - padR) / cols;
  var cellH = (H - padT - padB) / rows;

  ctx.clearRect(0, 0, W, H);

  // Grid lines
  ctx.strokeStyle = "#f3f4f6";
  ctx.lineWidth = 0.5;
  for (var r = 0; r <= rows; r++) {
    ctx.beginPath();
    ctx.moveTo(padL, padT + r * cellH);
    ctx.lineTo(padL + cols * cellW, padT + r * cellH);
    ctx.stroke();
  }
  for (var c = 0; c <= cols; c++) {
    ctx.beginPath();
    ctx.moveTo(padL + c * cellW, padT);
    ctx.lineTo(padL + c * cellW, padT + rows * cellH);
    ctx.stroke();
  }

  // Cells
  for (var r = 0; r < rows; r++) {
    for (var c = 0; c < cols; c++) {
      var v = matrix[r][c];
      ctx.fillStyle = heatColor(v);
      ctx.fillRect(padL + c * cellW, padT + r * cellH, cellW, cellH);
    }
  }

  // Row labels
  ctx.fillStyle = "#374151";
  ctx.font = "600 11px system-ui, sans-serif";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (var r = 0; r < rows; r++) {
    ctx.fillText(rowLabels[r], padL - 6, padT + r * cellH + cellH / 2);
  }

  // Column labels
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (var c = 0; c < cols; c++) {
    ctx.fillText(colLabels[c], padL + c * cellW + cellW / 2, padT + rows * cellH + 4);
  }
}

function heatColor(v) {
  // Indigo echelle: blanc (0) -> indigo fonce (1)
  v = Math.max(0, Math.min(1, v));
  var r = 238 - v * 180;
  var g = 242 - v * 180;
  var b = 255 - v * 100;
  return "rgb(" + Math.round(r) + "," + Math.round(g) + "," + Math.round(b) + ")";
}


/* ── Flow graph (decoder cross-attention) ── */

function drawFlow(canvas, cross, srcTokens, tgtTokens) {
  var ctx = canvas.getContext("2d");
  var dpr = window.devicePixelRatio || 1;
  var W = Math.max(440, 76 + (Math.max(srcTokens.length, tgtTokens.length) - 1) * 65);
  var H = parseInt(canvas.getAttribute("data-h")) || 300;
  canvas.width = W * dpr;
  canvas.height = H * dpr;
  canvas.style.width = W + "px";
  canvas.style.height = H + "px";
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

  // Fill white background
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, W, H);

  var T = tgtTokens.length;
  var S = srcTokens.length;

  // Compute positions
  var padL = 40, padR = 40, padT = 30, padB = 30;
  var drawW = W - padL - padR;
  var drawH = H - padT - padB;
  var ySrc = padT + drawH * 0.22;
  var yTgt = padT + drawH * 0.72;

  var xSrc = [];
  for (var i = 0; i < S; i++) {
    xSrc.push(padL + (i / (S - 1)) * drawW);
  }
  var xTgt = tgtTokens.map(function(_, index) {
    return T === 1 ? W / 2 : padL + (index / (T - 1)) * drawW;
  });

  // Find max weight
  var maxW = 0;
  for (var t = 0; t < T; t++) {
    var row = cross[t];
    for (var s = 0; s < S; s++) {
      if (row[s] > maxW) maxW = row[s];
    }
  }
  if (maxW === 0) maxW = 1;

  // Draw arrows
  for (var t = 0; t < T; t++) {
    var row = cross[t];
    for (var s = 0; s < S; s++) {
      var w = row[s];
      if (w < 0.03) continue;
      var alpha = 0.2 + 0.6 * (w / maxW);
      var lw = 1 + 4 * (w / maxW);
      ctx.beginPath();
      ctx.moveTo(xSrc[s], ySrc + 14);
      ctx.lineTo(xTgt[t], yTgt - 14);
      ctx.strokeStyle = "rgba(99, 102, 241, " + alpha.toFixed(2) + ")";
      ctx.lineWidth = lw;
      ctx.lineCap = "round";
      ctx.stroke();
    }
  }

  // Draw source tokens (rounded rects, dark indigo, white text)
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.font = "600 11px system-ui, sans-serif";
  var size = 28;
  var tokenWidth = 62;
  for (var i = 0; i < S; i++) {
    var x = xSrc[i] - tokenWidth / 2;
    var y = ySrc - size / 2;
    rrect(ctx, x, y, tokenWidth, size, 6);
    ctx.fillStyle = "#4338ca";
    ctx.fill();
    ctx.fillStyle = "#ffffff";
    ctx.fillText(srcTokens[i], xSrc[i], ySrc + 1);
  }

  // Draw result tokens (rounded rects, dark emerald, white text)
  for (var i = 0; i < T; i++) {
    var x = xTgt[i] - tokenWidth / 2;
    var y = yTgt - size / 2;
    rrect(ctx, x, y, tokenWidth, size, 6);
    ctx.fillStyle = "#047857";
    ctx.fill();
    ctx.fillStyle = "#ffffff";
    ctx.fillText(tgtTokens[i], xTgt[i], yTgt + 1);
  }

  // Labels
  ctx.fillStyle = "#9ca3af";
  ctx.font = "10px system-ui, sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "bottom";
  ctx.fillText("Entrée de l’encodeur", W / 2, ySrc - size / 2 - 4);
  ctx.textBaseline = "top";
  ctx.fillText("Tokens prédits par le décodeur", W / 2, yTgt + size / 2 + 4);
}

function rrect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}