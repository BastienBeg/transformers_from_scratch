"""Corpus synthétiques en français, découpages et assemblage des lots."""

from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
import random

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from src.tokenizer import (
    MAX_NUMBER,
    OPERATORS,
    Tokenizer,
    number_in_words,
)


@dataclass(frozen=True)
class FrenchExample:
    expression: str
    result: str
    operator: str
    operation_type: str


# Le corpus officiel fixe ces tailles de tirage, ainsi que les graines par type.
MAX_OPERATIONS_PER_TYPE = 400
RESERVED_OPERATIONS_PER_TYPE = 100
ENRICHMENT_SIZE = 6000
ENRICHMENT_POOL_SIZE = 12001
TARGETED_TYPES = ("3D-3D=3D", "3D-2D=3D")

Operation = tuple[str, int, int, int]


@dataclass
class TrainingData:
    train: list[FrenchExample]
    validation: list[FrenchExample]
    test: list[FrenchExample]


def _partition_operations(seed: int = 42):
    """Trie les opérations canoniques par type, puis réserve leurs partitions."""
    digits = [len(str(number)) for number in range(MAX_NUMBER + 1)]
    # Les deux ordres de l’exemple du notebook sont réservés au test.
    demo_left, demo_right = 11, 35
    demo_addition = (demo_left, demo_right, demo_left + demo_right)
    by_type = defaultdict(list)
    for left in range(MAX_NUMBER + 1):
        for right in range(left, MAX_NUMBER - left + 1):
            result = left + right
            by_type[digits[left], "+", digits[right], digits[result]].append(
                (left, right, result)
            )
        for right in range(left + 1):
            result = left - right
            by_type[digits[left], "-", digits[right], digits[result]].append(
                (left, right, result)
            )

    for (left_digits, operator, right_digits, result_digits), candidates in by_type.items():
        held_out = []
        if operator == "+" and demo_addition in candidates:
            candidates.remove(demo_addition)
            held_out.append(demo_addition)
        operation_type = f"{left_digits}D{operator}{right_digits}D={result_digits}D"
        rng = random.Random(f"{seed}_{operation_type}")
        sample_size = min(len(candidates), MAX_OPERATIONS_PER_TYPE - len(held_out))
        rows = rng.sample(candidates, sample_size) + held_out
        train_end = int(len(rows) * 0.8)
        validation_end = int(len(rows) * 0.9)
        sampled = set(rows)
        remaining = [row for row in candidates if row not in sampled]
        yield (
            operation_type, operator, rows[:train_end],
            rows[train_end:validation_end], rows[validation_end:], remaining,
        )


def _sample_round_robin(pools: list[Iterator[Operation]], max_examples: int) -> list[Operation]:
    """Prend une opération par type à chaque tour jusqu’au nombre d’expressions voulu."""
    selected = []
    count = 0
    while pools:
        next_round = []
        for pool in pools:
            operation = next(pool, None)
            if operation is None:
                continue
            next_round.append(pool)

            operator, left, right, _ = operation
            # Une addition commutée produit deux expressions qui restent ensemble.
            size = 2 if operator == "+" and left != right else 1
            if count + size <= max_examples:
                selected.append(operation)
                count += size
            if count == max_examples:
                return selected
        pools = next_round
    raise ValueError(f"Le réservoir contient seulement {count} des {max_examples} expressions demandées.")


def _write_examples(operations: list[Operation]) -> list[FrenchExample]:
    """Passe des opérations en chiffres aux phrases et à leurs cibles."""
    spellings = [number_in_words(number) for number in range(MAX_NUMBER + 1)]
    digits = [len(str(number)) for number in range(MAX_NUMBER + 1)]
    examples = []
    for operator, left, right, result in operations:
        orders = [(left, right)]
        if operator == "+" and left != right:
            orders.append((right, left))
        for a, b in orders:
            examples.append(FrenchExample(
                expression=f"{spellings[a]} {OPERATORS[operator]} {spellings[b]} égale",
                result=spellings[result],
                operator=operator,
                operation_type=f"{digits[a]}D{operator}{digits[b]}D={digits[result]}D",
            ))
    return examples


def prepare_data(seed: int = 42) -> TrainingData:
    """Sépare les opérations, enrichit le train puis les écrit en français."""
    train, validation, test = [], [], []
    pools = {}
    for kind, operator, train_rows, validation_rows, test_rows, remaining in _partition_operations(seed):
        train.extend((operator, *row) for row in train_rows)
        validation.extend((operator, *row) for row in validation_rows)
        test.extend((operator, *row) for row in test_rows)

        # Ces opérations réservées sont exclues du tirage complémentaire historique.
        reserve_rng = random.Random(f"{seed}_{kind}_fresh")
        reserved = set(reserve_rng.sample(remaining, min(RESERVED_OPERATIONS_PER_TYPE, len(remaining))))
        eligible = [row for row in remaining if row not in reserved]
        if eligible:
            enrichment_rng = random.Random(f"{seed}_{kind}_augmentation")
            draws = enrichment_rng.sample(eligible, min(ENRICHMENT_POOL_SIZE, len(eligible)))
            pools[kind] = iter([(operator, *row) for row in draws])

    # Un quart des expressions ajoutées provient de chacun des deux types ciblés.
    for kind in TARGETED_TYPES:
        train.extend(_sample_round_robin([pools[kind]], ENRICHMENT_SIZE // 4))
    other_pools = [pool for kind, pool in pools.items() if kind not in TARGETED_TYPES]
    train.extend(_sample_round_robin(other_pools, ENRICHMENT_SIZE // 2))

    return TrainingData(_write_examples(train), _write_examples(validation), _write_examples(test))


def collate_fn(batch, pad_id: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Ajoute du padding à droite, indépendamment pour chacun des trois tenseurs."""
    sources, prefixes, targets = zip(*batch)
    return (
        pad_sequence(sources, batch_first=True, padding_value=pad_id),
        pad_sequence(prefixes, batch_first=True, padding_value=pad_id),
        pad_sequence(targets, batch_first=True, padding_value=pad_id),
    )


def make_loader(
    examples: list[FrenchExample],
    tokenizer: Tokenizer,
    batch_size: int = 128,
    *,
    shuffle: bool = False,
    seed: int = 42,
) -> DataLoader:
    """Préencode les textes et ajoute le padding à droite par lot."""
    rows = []
    for example in examples:
        source, _ = tokenizer.encode_expression(example.expression)
        result = tokenizer.encode_result(example.result)
        # Le préfixe fourni est décalé d’un token par rapport à la cible.
        rows.append(
            (
                torch.tensor(source, dtype=torch.long),
                torch.tensor([tokenizer.bos_id, *result], dtype=torch.long),
                torch.tensor([*result, tokenizer.eos_id], dtype=torch.long),
            )
        )

    return DataLoader(
        rows,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=torch.Generator().manual_seed(seed),
        collate_fn=lambda batch: collate_fn(batch, tokenizer.pad_id),
    )
