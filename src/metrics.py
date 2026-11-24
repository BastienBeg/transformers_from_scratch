import torch


def sequence_accuracy(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    pad_token_id: int,
) -> float:
    """Pourcentage de séquences exactement correctes (padding ignoré)."""
    mask = targets != pad_token_id
    correct = (predictions == targets) | (~mask)
    exact_match = correct.all(dim=1).float().mean().item()
    return exact_match


def token_accuracy(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    pad_token_id: int,
) -> float:
    """Pourcentage de tokens corrects (hors padding)."""
    mask = targets != pad_token_id
    correct = (predictions == targets) & mask
    total = mask.sum().item()
    if total == 0:
        return 0.0
    return correct.sum().item() / total