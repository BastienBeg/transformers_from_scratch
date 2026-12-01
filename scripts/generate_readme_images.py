"""Génère les images du README : courbes d'entraînement + heatmap d'attention."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.model import TransformerSeq2Seq
from src.tokenizer import CharTokenizer
from src.model_utils import load_best_run, get_attention

OUT = Path(__file__).resolve().parent.parent / "docs"
OUT.mkdir(parents=True, exist_ok=True)

# Tête montrée dans le README : chaque token regarde son voisin de droite
# (le chiffre de rang inférieur, d'où vient la retenue).
LAYER, HEAD = 1, 0


def generate_training_curves():
    """Charge le meilleur run et trace loss + accuracy."""
    model, config, results, cid, rid = load_best_run(TransformerSeq2Seq)
    history = results.get("history", [])
    if not history:
        print("Pas d'historique pour le best run, skipping courbes.")
        return

    epochs = list(range(1, len(history) + 1))
    train_loss = [h["train"]["loss"] for h in history]
    eval_loss = [h["eval"]["loss"] for h in history]
    eval_acc = [h["eval"]["sequence_accuracy"] for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.5))

    ax1.plot(epochs, train_loss, label="Train", color="#6366f1", linewidth=1.5)
    ax1.plot(epochs, eval_loss, label="Validation", color="#f59e0b", linewidth=1.5)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend(frameon=False)
    ax1.grid(True, alpha=0.3)

    best_acc = max(eval_acc)
    best_epoch_idx = eval_acc.index(best_acc)
    ax2.plot(epochs, eval_acc, color="#10b981", linewidth=1.5)
    ax2.scatter([epochs[best_epoch_idx]], [best_acc], color="#059669", s=40, zorder=5)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Sequence Accuracy")
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(-0.05, 1.05)

    fig.suptitle(
        f"Entraînement du modèle de démo ({cid}/run_{rid:03d})",
        fontsize=11, fontweight="bold", y=1.02
    )
    plt.tight_layout()
    path = OUT / "training_curves.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Courbes sauvegardées : {path}")


def generate_attention_heatmap():
    """Génère la heatmap d'attention de l'encodeur pour 199+1=."""
    model, config, results, cid, rid = load_best_run(TransformerSeq2Seq)
    tokenizer = CharTokenizer(config)

    attn = get_attention(model, tokenizer, "199+1=", max_len=6)
    layer, head = LAYER, HEAD
    src_tokens = attn["src_tokens"]
    matrix = attn["encoder"][layer, head].cpu().numpy()
    S = len(src_tokens)

    fig, ax = plt.subplots(figsize=(5.5, 5))
    im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(S))
    ax.set_yticks(range(S))
    ax.set_xticklabels(src_tokens, fontsize=12)
    ax.set_yticklabels(src_tokens, fontsize=12)
    ax.set_title(
        f"Self-attention de l'encodeur (couche {layer}, tête {head})\npour 199 + 1 = 200",
        fontsize=11
    )

    for i in range(S):
        for j in range(S):
            v = matrix[i, j]
            if v > 0.05:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        fontsize=8, color="black" if v < 0.7 else "white")

    cbar = plt.colorbar(im, ax=ax, fraction=0.046)
    cbar.set_label("Poids d'attention", fontsize=9)
    plt.tight_layout()
    path = OUT / "attention_heatmap.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Heatmap sauvegardée : {path}")


if __name__ == "__main__":
    generate_training_curves()
    generate_attention_heatmap()
    print("Terminé.")