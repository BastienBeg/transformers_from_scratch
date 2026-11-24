import random
import torch
from collections import Counter
from torch.utils.data import Dataset


def _eval(expr: str) -> int:
    """Calcule le résultat d'une expression comme ``"54+39="``."""
    expr = expr.rstrip("=")
    op_idx = max(expr.find("+"), expr.find("-"))
    a = int(expr[:op_idx])
    op = expr[op_idx]
    b = int(expr[op_idx + 1 :])
    if op == "+":
        return a + b
    return a - b


class ArithmeticDataset(Dataset):
    """Génération d'opérations aléatoires (addition/soustraction).

    Si ``balanced=True``, répartit uniformément le budget entre les
    différentes longueurs de résultat (1-digit, 2-digit, …).
    """

    def __init__(
        self,
        num_digits: int,
        operators: list[str],
        size: int,
        seed: int = 42,
        exclude: set[tuple[str, str]] | None = None,
        balanced: bool = False,
    ):
        self.num_digits = num_digits
        self.operators = operators
        self.size = size
        self.balanced = balanced
        if exclude is None:
            exclude = set()
        self.pairs: list[tuple[str, str]] = []
        low = 0
        high = 10**num_digits - 1

        if balanced:
            max_result_digits = num_digits + 1
            per_bucket = size // max_result_digits
            for target_len in range(1, max_result_digits + 1):
                self._fill_bucket(
                    target_len, per_bucket, operators, low, high, exclude,
                    seed + target_len,
                )
            remaining = size - len(self.pairs)
            if remaining > 0:
                self._fill_any(remaining, operators, low, high, exclude, seed + 99)
        else:
            self._fill_any(size, operators, low, high, exclude, seed)

    def _fill_bucket(self, target_len, count, operators, low, high, exclude, seed):
        rng = random.Random(seed)
        target = len(self.pairs) + count
        attempts = 0
        while len(self.pairs) < target and attempts < count * 50:
            attempts += 1
            op = rng.choice(operators)
            a = rng.randint(low, high)
            b = rng.randint(low, high)
            if op == "-" and a < b:
                a, b = b, a
            expr = f"{a}{op}{b}="
            result = str(_eval(expr))
            pair = (expr, result)
            if pair not in exclude and len(result) == target_len:
                self.pairs.append(pair)

    def _fill_any(self, count, operators, low, high, exclude, seed):
        rng = random.Random(seed)
        target = min(len(self.pairs) + count, self.size)
        while len(self.pairs) < target:
            op = rng.choice(operators)
            a = rng.randint(low, high)
            b = rng.randint(low, high)
            if op == "-" and a < b:
                a, b = b, a
            expr = f"{a}{op}{b}="
            result = str(_eval(expr))
            pair = (expr, result)
            if pair not in exclude:
                self.pairs.append(pair)

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> tuple[str, str]:
        return self.pairs[idx]


def collate_fn(
    batch: list[tuple[str, str]],
    tokenizer,
    pad_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Assemble un batch : src, tgt_in (shifted right), tgt_out.

    Le résultat est inversé (LSB-first) pour faciliter l'apprentissage
    des retenues : le modèle prédit d'abord les unités.
    """
    src_texts = [item[0] for item in batch]
    tgt_raw = [item[1] for item in batch]

    src_ids = tokenizer.encode_batch(src_texts)
    src = tokenizer.pad_sequences(src_ids, pad_token_id)

    max_tgt_len = max(len(r) for r in tgt_raw) + 1

    tgt_in_list = []
    tgt_out_list = []
    for r in tgt_raw:
        rev = r[::-1]
        tgt_in_ids = tokenizer.encode("=" + rev)
        tgt_out_ids = tokenizer.encode(rev) + [pad_token_id]
        padding = [pad_token_id] * (max_tgt_len - len(tgt_in_ids))
        tgt_in_list.append(tgt_in_ids + padding)
        tgt_out_list.append(tgt_out_ids + padding)

    tgt_in = torch.tensor(tgt_in_list, dtype=torch.long)
    tgt_out = torch.tensor(tgt_out_list, dtype=torch.long)

    return src, tgt_in, tgt_out


# ── Fonctions pour le dataset équilibré par type ──


def _digit_range(digits: int) -> tuple[int, int]:
    """Intervalle des entiers à *digits* chiffres (ex: 2 → (10, 99))."""
    if digits == 1:
        return 0, 9
    return 10 ** (digits - 1), 10**digits - 1


def _op_type(expr: str, result: str) -> str:
    """Type d'opération : ``"2D+3D=3D"``."""
    e = expr.rstrip("=")
    op_idx = max(e.find("+"), e.find("-"))
    a, b = e[:op_idx], e[op_idx + 1 :]
    op = e[op_idx]
    return f"{len(a)}D{op}{len(b)}D={len(result)}D"


def discover_types(
    num_digits: int, operators: list[str]
) -> list[tuple[int, str, int, int]]:
    """Liste tous les types d'opérations possibles pour N chiffres.

    Exemple avec N=3 : ``[(1, '+', 1, 1), (1, '+', 1, 2), …]``
    """
    types = []
    for a_digits in range(1, num_digits + 1):
        for b_digits in range(1, num_digits + 1):
            for op in operators:
                if op == "-" and a_digits < b_digits:
                    continue
                a_min, a_max = _digit_range(a_digits)
                b_min, b_max = _digit_range(b_digits)
                if op == "+":
                    r_min = len(str(a_min + b_min))
                    r_max = len(str(a_max + b_max))
                else:
                    if a_digits > b_digits:
                        min_result = max(0, a_min - b_max)
                    else:
                        min_result = 0
                    max_result = a_max - b_min
                    r_min = len(str(min_result))
                    r_max = len(str(max_result))
                for r_digits in range(r_min, r_max + 1):
                    types.append((a_digits, op, b_digits, r_digits))
    return types


def generate_balanced_dataset(
    num_digits: int,
    operators: list[str],
    size: int,
    seed: int = 42,
    min_per_type: int = 2,
) -> list[tuple[str, str]]:
    """Génère un dataset où chaque type d'opération reçoit le même budget.

    Utile pour éviter que le modèle apprenne des biais de distribution
    (ex : toujours répondre « sans retenue » parce que c'est majoritaire).
    """
    types = discover_types(num_digits, operators)
    num_types = len(types)
    per_type = max(min_per_type, size // num_types)
    pairs = []

    for a_digits, op, b_digits, r_digits in types:
        a_min, a_max = _digit_range(a_digits)
        b_min, b_max = _digit_range(b_digits)
        rng = random.Random(f"{seed}_{a_digits}{op}{b_digits}={r_digits}")
        count = 0
        attempts = 0
        max_attempts = per_type * 100

        if op == "-":
            gen_a_min, gen_a_max = b_min, b_max
            gen_b_min, gen_b_max = a_min, a_max
        else:
            gen_a_min, gen_a_max = a_min, a_max
            gen_b_min, gen_b_max = b_min, b_max

        while count < per_type and attempts < max_attempts:
            attempts += 1
            a = rng.randint(gen_a_min, gen_a_max)
            b = rng.randint(gen_b_min, gen_b_max)
            if op == "-" and a < b:
                a, b = b, a
            result = a + b if op == "+" else a - b
            if len(str(result)) != r_digits:
                continue
            expr = f"{a}{op}{b}="
            pairs.append((expr, str(result)))
            count += 1

    return pairs


def explore_dataset(
    pairs: list[tuple[str, str]], title: str = "Dataset"
) -> Counter:
    """Affiche la distribution des types d'opérations dans le dataset."""
    stats = Counter()
    for expr, result in pairs:
        key = _op_type(expr, result)
        stats[key] += 1

    total = len(pairs)
    print(f"=== {title} ===")
    print(f"Total: {total} examples, {len(stats)} types")
    print(f"{'Type':<20} {'Count':>8} {'Pct':>8}")
    print("-" * 38)
    for key in sorted(stats):
        c = stats[key]
        print(f"{key:<20} {c:>8} {100 * c / total:>7.1f}%")
    return stats


def split_by_type(
    pairs: list[tuple[str, str]],
    train_ratio: float = 0.8,
    seed: int = 42,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Sépare train/val en préservant la proportion de chaque type."""
    by_type: dict[str, list[tuple[str, str]]] = {}
    for expr, result in pairs:
        key = _op_type(expr, result)
        if key not in by_type:
            by_type[key] = []
        by_type[key].append((expr, result))

    train, val = [], []
    for key, items in by_type.items():
        rng = random.Random(f"{seed}_{key}")
        rng.shuffle(items)
        split = max(1, int(len(items) * train_ratio))
        train.extend(items[:split])
        val.extend(items[split:])

    return train, val