"""Tokenisation et graphie des nombres écrits en français."""

import re
import unicodedata


MAX_NUMBER = 999
OPERATORS = {"+": "plus", "-": "moins"}

_SMALL = (
    "zéro un deux trois quatre cinq six sept huit neuf dix onze douze treize "
    "quatorze quinze seize"
).split()
_TENS = "vingt trente quarante cinquante soixante".split()
_HYPHENS = str.maketrans("‐‑–", "---")


def number_in_words(number: int) -> str:
    """Formate un entier de 0 à 999 pour la génération des données."""
    if not 0 <= number <= MAX_NUMBER:
        raise ValueError(f"Nombre hors plage (0 à {MAX_NUMBER}).")
    if number >= 100:
        hundreds, remainder = divmod(number, 100)
        prefix = "cent" if hundreds == 1 else f"{_SMALL[hundreds]} cent"
        if remainder:
            return f"{prefix} {number_in_words(remainder)}"
        return prefix if hundreds == 1 else f"{prefix}s"
    if number < len(_SMALL):
        return _SMALL[number]
    if number < 20:
        return f"dix-{_SMALL[number - 10]}"
    if number < 70:
        tens, units = divmod(number, 10)
        word = _TENS[tens - 2]
        if units == 0:
            return word
        if units == 1:
            return f"{word} et un"
        return f"{word}-{_SMALL[units]}"
    if number == 71:
        return "soixante et onze"
    if number < 80:
        return f"soixante-{number_in_words(number - 60)}"
    if number == 80:
        return "quatre-vingts"
    return f"quatre-vingt-{number_in_words(number - 80)}"


def _tokens(text: str) -> tuple[str, ...]:
    normalized = unicodedata.normalize("NFC", text).casefold().translate(_HYPHENS)
    # Le trait d’union fait partie du vocabulaire et de la cible générée.
    return tuple(normalized.replace("-", " - ").split())


class Tokenizer:
    """Encode des mots et des traits d’union dans un vocabulaire partagé."""

    def __init__(self):
        # Ce lexique textuel valide les graphies. Il ne conserve aucune valeur entière.
        self._spellings = {
            _tokens(number_in_words(number)) for number in range(MAX_NUMBER + 1)
        }
        words = {word for spelling in self._spellings for word in spelling}
        lexical_tokens = sorted(words | set(OPERATORS.values()) | {"égale"})
        self.vocab = ("[PAD]", "[BOS]", "[EOS]", *lexical_tokens)
        self.stoi = {word: index for index, word in enumerate(self.vocab)}
        self.pad_id, self.bos_id, self.eos_id = 0, 1, 2
        max_number_tokens = max(map(len, self._spellings))
        self.max_result_tokens = max_number_tokens + 1
        self.max_source_tokens = 2 * max_number_tokens + 2

    def _encode(self, tokens: tuple[str, ...]) -> list[int]:
        return [self.stoi[token] for token in tokens]

    @staticmethod
    def _join(tokens: tuple[str, ...]) -> str:
        return re.sub(r"(?<=\w) - (?=\w)", "-", " ".join(tokens))

    def encode_expression(self, text: str) -> tuple[list[int], str | None]:
        """Renvoie les IDs jusqu’à « égale » et la réponse proposée à part."""
        tokens = _tokens(text.replace("=", " égale "))
        equal_positions = [
            i for i, token in enumerate(tokens) if token in {"égale", "egale"}
        ]
        if len(equal_positions) != 1:
            raise ValueError("L’expression doit contenir un seul « égale ».")
        equal = equal_positions[0]
        expression, claim = tokens[:equal], tokens[equal + 1 :]
        operator_positions = [
            i for i, token in enumerate(expression) if token in OPERATORS.values()
        ]
        if len(operator_positions) != 1:
            raise ValueError("L’expression doit contenir « plus » ou « moins ».")
        operator = operator_positions[0]
        left, right = expression[:operator], expression[operator + 1 :]
        if left not in self._spellings or right not in self._spellings:
            raise ValueError("Les opérandes doivent être écrits en lettres, de zéro à 999.")
        if claim and claim not in self._spellings:
            raise ValueError("Le résultat proposé doit être écrit en lettres, de zéro à 999.")
        # Le texte proposé reste disponible pour la comparaison après génération.
        return self._encode((*expression, "égale")), self._join(claim) if claim else None

    def encode_result(self, text: str) -> list[int]:
        tokens = _tokens(text)
        if tokens not in self._spellings:
            raise ValueError("Le résultat doit être écrit en lettres, de zéro à 999.")
        return self._encode(tokens)

    def decode_result(self, ids: list[int]) -> str:
        """Recompose la sortie brute, jusqu’au premier marqueur de fin éventuel."""
        end = ids.index(self.eos_id) if self.eos_id in ids else len(ids)
        return self._join(tuple(self.vocab[index] for index in ids[:end]))
