"""Entraînement par époques du Transformer français."""

from copy import deepcopy
from math import isfinite
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.config import Config
from src.dataset import FrenchExample
from src.evaluation import diagnose, exact_rate
from src.model_utils import RUNS_DIR, save_run
from src.tokenizer import Tokenizer
from src.metrics import sequence_accuracy, token_accuracy


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    pad_token_id: int,
    device: torch.device,
) -> dict:
    """Une epoch : forward, loss, backward, step. Retourne loss + accuracy."""
    model.train()
    total_loss = 0.0
    total_tok_acc = 0.0
    total_seq_acc = 0.0
    n_batches = len(dataloader)
    if not n_batches:
        raise ValueError("Le flux d’entraînement ne contient aucun lot.")

    for src, tgt_in, tgt_out in dataloader:
        src = src.to(device)
        tgt_in = tgt_in.to(device)
        tgt_out = tgt_out.to(device)

        logits = model(src, tgt_in)
        loss = loss_fn(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        preds = logits.argmax(dim=-1)
        total_loss += loss.item()
        total_tok_acc += token_accuracy(preds, tgt_out, pad_token_id)
        total_seq_acc += sequence_accuracy(preds, tgt_out, pad_token_id)

    return {
        "loss": total_loss / n_batches,
        "token_accuracy": total_tok_acc / n_batches,
        "sequence_accuracy": total_seq_acc / n_batches,
    }


def train(
    model: nn.Module,
    train_loader: DataLoader,
    validation_rows: list[FrenchExample],
    test_rows: list[FrenchExample],
    tokenizer: Tokenizer,
    config: Config,
    *,
    directory: Path = RUNS_DIR,
) -> str:
    """Entraîne le modèle puis sauvegarde les poids de la meilleure époque."""
    if config.n_epochs is None or config.n_epochs < 1:
        raise ValueError("Choisir au moins une époque d’entraînement.")
    if not len(train_loader) or not validation_rows or not test_rows:
        raise ValueError("Préparer des jeux d’entraînement, de validation et de test non vides.")

    device = next(model.parameters()).device
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    loss_fn = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id)
    history = []
    best_accuracy = -1.0

    for epoch in range(1, config.n_epochs + 1):
        train_metrics = train_epoch(
            model, train_loader, optimizer, loss_fn, tokenizer.pad_id, device,
        )
        if not isfinite(train_metrics["loss"]):
            raise FloatingPointError(f"Perte non finie à l’époque {epoch}.")

        # La validation génère la réponse entière à partir de [BOS].
        validation = diagnose(model, tokenizer, validation_rows)
        accuracy = exact_rate(validation)
        history.append({"epoch": epoch, "train": train_metrics, "validation_exact": accuracy})
        print(f"Époque {epoch:3d} · perte {train_metrics['loss']:.4f} · validation {accuracy:.1%}")

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_epoch = epoch
            best_validation = validation
            best_weights = deepcopy(model.state_dict())

    # Le jeu de test intervient une seule fois, après le choix des poids.
    model.load_state_dict(best_weights)
    metrics = {
        "best_epoch": best_epoch,
        "val_exact": best_accuracy,
        "validation": best_validation,
        "test": diagnose(model, tokenizer, test_rows),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
    }
    config_id, run_id = save_run(
        model, config, history=history, metrics=metrics,
        base_dir=directory,
    )
    return f"{config_id}/run_{run_id:03d}"
