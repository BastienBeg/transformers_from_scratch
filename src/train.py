import copy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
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


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    loss_fn: nn.Module,
    pad_token_id: int,
    device: torch.device,
) -> dict:
    """Évaluation sur le jeu de validation (sans gradients)."""
    model.eval()
    total_loss = 0.0
    total_tok_acc = 0.0
    total_seq_acc = 0.0
    n_batches = len(dataloader)

    for src, tgt_in, tgt_out in dataloader:
        src = src.to(device)
        tgt_in = tgt_in.to(device)
        tgt_out = tgt_out.to(device)

        logits = model(src, tgt_in)
        loss = loss_fn(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))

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
    eval_loader: DataLoader,
    n_epochs: int,
    learning_rate: float,
    pad_token_id: int,
    device: torch.device,
    patience: int = 5,
    config=None,
    save_dir: str | None = None,
) -> tuple[list[dict], int | None]:
    """Boucle d'entraînement avec early stopping.

    À la fin, le modèle est restauré avec les poids de la meilleure époque
    (val sequence accuracy). Si *config* et *save_dir* sont fournis, ce
    checkpoint est sauvegardé via ``save_run`` : un entraînement = un run.
    Retourne ``(history, run_id)``.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.CrossEntropyLoss()

    history = []
    best_acc = 0.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    best_metrics: dict = {}
    run_id = None

    for epoch in range(n_epochs):
        train_metrics = train_epoch(
            model, train_loader, optimizer, loss_fn, pad_token_id, device
        )
        eval_metrics = evaluate(
            model, eval_loader, loss_fn, pad_token_id, device
        )

        current_acc = eval_metrics["sequence_accuracy"]
        is_best = current_acc > best_acc

        print(
            f"Epoch {epoch + 1:2d} | "
            f"train loss: {train_metrics['loss']:.4f} | "
            f"eval loss: {eval_metrics['loss']:.4f} | "
            f"eval seq acc: {current_acc:.3f}"
            f"{'  ★ best' if is_best else ''}"
        )

        record = {"train": train_metrics, "eval": eval_metrics}
        history.append(record)

        if is_best:
            best_acc = current_acc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            best_metrics = {
                "best_epoch": epoch + 1,
                "val_loss": eval_metrics["loss"],
                "val_seq_acc": current_acc,
                "val_tok_acc": eval_metrics["token_accuracy"],
            }
        elif epoch - best_epoch >= patience:
            print(
                f"Early stopping at epoch {epoch + 1} "
                f"(no improvement for {patience} epochs)"
            )
            break

    model.load_state_dict(best_state)

    if config is not None and save_dir is not None and best_metrics:
        from src.model_utils import save_run

        _, run_id = save_run(
            model, config, history=history, metrics=best_metrics, base_dir=save_dir
        )

    return history, run_id
