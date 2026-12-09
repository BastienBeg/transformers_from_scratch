"""Génère la courbe d’apprentissage et la carte d’attention de la démo."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import torch

from src.model_utils import DEMO_RUN, inspect_attention, load_run
from src.tokenizer import Tokenizer

OUT = Path(__file__).resolve().parents[1] / "docs"
EXPRESSION = "onze plus trente-cinq égale"


def generate_training_curves(results):
    history = results["history"]
    scored = [row for row in history if "validation_exact" in row]
    trained = [row for row in history if row.get("train") is not None]
    best = results["metrics"]
    fig, (loss, accuracy) = plt.subplots(1, 2, figsize=(9, 3.3), layout="constrained")
    loss.plot([row["epoch"] for row in trained], [row["train"]["loss"] for row in trained], color="#6366f1")
    loss.set(ylabel="Perte d’entraînement")
    accuracy.plot([row["epoch"] for row in scored], [row["validation_exact"] for row in scored], color="#047857")
    accuracy.scatter(best["best_epoch"], best["val_exact"], color="#047857", zorder=3)
    accuracy.set(ylabel="Exact match en validation", ylim=(0, 1.05))
    accuracy.yaxis.set_major_formatter(PercentFormatter(1))
    for axis in (loss, accuracy):
        axis.set(xlabel="Époques")
        axis.grid(alpha=.25)
    fig.savefig(OUT / "training_curves.png", dpi=160)
    plt.close(fig)


def generate_attention_heatmap(model, tokenizer):
    attention = inspect_attention(model, tokenizer, EXPRESSION)
    tokens = attention["src_tokens"]
    matrix = attention["encoder"][0, 0]
    positions = range(len(tokens))
    fig, axis = plt.subplots(figsize=(5.8, 4.5), layout="constrained")
    image = axis.imshow(matrix, cmap="Purples", vmin=0, vmax=1)
    axis.set_xticks(positions, tokens, rotation=25, ha="right")
    axis.set_yticks(positions, tokens)
    axis.set(title="Attention de l’encodeur · couche 1, tête 1", xlabel="Token consulté", ylabel="Token de départ")
    for i in positions:
        for j in positions:
            value = matrix[i, j].item()
            if value >= .05:
                axis.text(j, i, f"{value:.2f}", ha="center", va="center",
                          color="white" if value > .65 else "#252342", fontsize=9)
    fig.colorbar(image, ax=axis, label="Poids d’attention")
    fig.savefig(OUT / "attention_heatmap.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    torch.set_num_threads(2)
    tokenizer = Tokenizer()
    model, _, results = load_run(DEMO_RUN, tokenizer)
    generate_training_curves(results)
    generate_attention_heatmap(model, tokenizer)
