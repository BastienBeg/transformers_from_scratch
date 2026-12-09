"""Exact match en génération libre et exemples d’erreurs."""

from collections import defaultdict

from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from src.dataset import FrenchExample, make_loader
from src.model_utils import generate_words
from src.tokenizer import Tokenizer
from src.model import TransformerSeq2Seq


def evaluate_predictions(
    model: nn.Module, tokenizer: Tokenizer, batches: DataLoader
) -> tuple[list[list[int]], list[bool]]:
    """Collecte les sorties brutes et compare les séquences, [EOS] compris."""
    predictions, correct = [], []
    for source, _, target in batches:
        generated = generate_words(model, tokenizer, source).cpu()
        # Les cibles du lot et les générations doivent avoir la même largeur.
        expected = F.pad(
            target,
            (0, tokenizer.max_result_tokens - target.size(1)),
            value=tokenizer.pad_id,
        )
        predictions.extend(generated.tolist())
        correct.extend((generated == expected).all(dim=1).tolist())
    return predictions, correct


def diagnose(
    model: TransformerSeq2Seq, tokenizer: Tokenizer, rows: list[FrenchExample]
) -> dict:
    """Compte les réponses exactes et retient la première erreur de chaque type."""
    predictions, hits = evaluate_predictions(model, tokenizer, make_loader(rows, tokenizer))
    groups = defaultdict(lambda: {"correct": 0, "total": 0})
    errors = {}
    for row, ids, hit in zip(rows, predictions, hits, strict=True):
        for key in ("total", row.operator, row.operation_type):
            groups[key]["correct"] += int(hit)
            groups[key]["total"] += 1
        if not hit and row.operation_type not in errors:
            errors[row.operation_type] = {
                "expression": row.expression,
                "expected": row.result,
                "predicted": tokenizer.decode_result(ids),
                "terminated": tokenizer.eos_id in ids,
            }
    return {"groups": dict(groups), "examples": list(errors.values())}


def exact_rate(diagnostic: dict) -> float:
    score = diagnostic["groups"]["total"]
    return score["correct"] / score["total"]
