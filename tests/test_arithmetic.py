from dataclasses import astuple
from hashlib import sha256
import json

import pytest
import torch
from torch import nn

from src.config import Config
from src.dataset import (
    FrenchExample,
    make_loader,
    prepare_data,
)
from src.evaluation import evaluate_predictions
from src.model_utils import (
    Prediction,
    generate_words,
    load_run,
    make_model,
    predict,
)
from src.tokenizer import Tokenizer, number_in_words
from src.model_utils import save_run


@pytest.fixture
def tokenizer():
    return Tokenizer()


def test_source_uses_text_and_keeps_claim_separate(tokenizer):
    source, claim = tokenizer.encode_expression(" ONZE plus trente‑cinq = QUARANTE–SIX ")
    assert [tokenizer.vocab[i] for i in source] == [
        "onze", "plus", "trente", "-", "cinq", "égale"
    ]
    assert claim == "quarante-six"
    assert tokenizer.encode_expression("onze plus trente-cinq egale") == (source, None)
    assert tokenizer.encode_expression("onze plus trente-cinq égale quarante-sept") == (
        source, "quarante-sept"
    )
    for text in ("onze plus 35 égale", "mille moins un égale", "onze plus un égale 12"):
        with pytest.raises(ValueError):
            tokenizer.encode_expression(text)


@pytest.mark.parametrize(
    ("number", "spelling"),
    [
        (0, "zéro"),
        (71, "soixante et onze"),
        (80, "quatre-vingts"),
        (81, "quatre-vingt-un"),
        (100, "cent"),
        (200, "deux cents"),
        (201, "deux cent un"),
        (280, "deux cent quatre-vingts"),
        (999, "neuf cent quatre-vingt-dix-neuf"),
    ],
)
def test_number_spellings(number, spelling):
    assert number_in_words(number) == spelling


def test_every_number_round_trips(tokenizer):
    spellings = set()
    for n in range(1000):
        spelling = number_in_words(n)
        result = tokenizer.encode_result(spelling)
        assert len(result) < tokenizer.max_result_tokens
        assert tokenizer.decode_result([*result, tokenizer.eos_id]) == spelling
        spellings.add(tuple(result))
    assert len(spellings) == 1000
    for number in (-1, 1000):
        with pytest.raises(ValueError):
            number_in_words(number)
    longest = number_in_words(999)
    source, _ = tokenizer.encode_expression(f"{longest} moins {longest} égale")
    assert len(source) == tokenizer.max_source_tokens


def test_splits_are_reproducible_disjoint_and_within_bounds():
    data = prepare_data()
    assert data == prepare_data()
    splits = (data.train, data.validation, data.test)
    groups = []
    spellings = {number_in_words(n): n for n in range(1000)}
    for split in splits:
        operations = set()
        expressions = set()
        for example in split:
            left_text, _, right_text = example.expression.removesuffix(" égale").partition(
                " plus " if example.operator == "+" else " moins "
            )
            left, right = spellings[left_text], spellings[right_text]
            result = left + right if example.operator == "+" else left - right
            assert 0 <= result <= 999
            assert spellings[example.result] == result
            assert example.operation_type == (
                f"{len(str(left))}D{example.operator}{len(str(right))}D={len(str(result))}D"
            )
            operands = sorted((left, right)) if example.operator == "+" else (left, right)
            operations.add((example.operator, *operands))
            expressions.add(example.expression)
        assert len(expressions) == len(split)
        groups.append(operations)
    assert len(set.union(*groups)) == sum(map(len, groups))
    for group in groups:
        assert any(a >= 100 or b >= 100 for _, a, b in group)
    assert ("+", 11, 35) in groups[2]
    test_expressions = {example.expression for example in splits[2]}
    assert "onze plus trente-cinq égale" in test_expressions
    assert "trente-cinq plus onze égale" in test_expressions


def test_official_corpus_keeps_its_examples_and_order():
    data = prepare_data()
    assert (len(data.train), len(data.validation), len(data.test)) == (13009, 871, 881)
    fingerprints = [
        sha256(json.dumps([astuple(row) for row in rows], ensure_ascii=False).encode()).hexdigest()
        for rows in (data.train, data.validation, data.test)
    ]
    assert fingerprints == [
        "166003424a27585d9e5c8a5b96fef82e5695381a0b12b65e47377bdf440105c3",
        "41dce96974aa2fb0f494f0b8a9ae2dd1c437a1b6c11977034fcad6246834a317",
        "54cad90758b59436690e79842eb8c48af086bf78fe38bdede72b977d9a4f186b",
    ]


EXAMPLES = [
    FrenchExample("onze plus trente-cinq égale", "quarante-six", "+", "2D+2D=2D"),
    FrenchExample("un moins un égale", "zéro", "-", "1D-1D=1D"),
]


def test_decoder_targets_follow_the_order_of_the_french_words(tokenizer):
    source, decoder_input, target = next(iter(make_loader(EXAMPLES, tokenizer)))
    words = tokenizer.encode_result("quarante-six")
    zero = tokenizer.encode_result("zéro")
    pad = tokenizer.pad_id
    assert source[1, -1] == pad
    assert decoder_input.tolist() == [
        [tokenizer.bos_id, *words],
        [tokenizer.bos_id, *zero, pad, pad],
    ]
    assert target.tolist() == [
        [*words, tokenizer.eos_id],
        [*zero, tokenizer.eos_id, pad, pad],
    ]


def test_generation_ends_independently_and_compares_claim(tokenizer):
    class ScriptedModel(nn.Module):
        def __init__(self, terminate=True):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(1))
            self.terminate = terminate

        def forward(self, source, prefix):
            step = prefix.size(1) - 1
            endings = [
                [*tokenizer.encode_result("quarante-six"), tokenizer.eos_id],
                [*tokenizer.encode_result("zéro"), tokenizer.eos_id],
            ]
            extra_token = tokenizer.stoi["un"]
            example_ids = [
                (ending if self.terminate else []) + [extra_token] * tokenizer.max_result_tokens
                for ending in endings
            ]
            example_ids = [ids[:tokenizer.max_result_tokens] for ids in example_ids]
            row = (source[:, 0] == tokenizer.stoi["un"]).long()
            next_ids = source.new_tensor(example_ids)[row, step]
            logits = self.weight.new_zeros((len(source), prefix.size(1), len(tokenizer.vocab)))
            logits[:, -1].scatter_(1, next_ids[:, None], 1)
            return logits

    batches = make_loader(EXAMPLES, tokenizer)
    source, _, _ = next(iter(batches))
    model = ScriptedModel()
    generated = generate_words(model, tokenizer, source)
    assert generated[1, 2:].eq(tokenizer.pad_id).all()
    assert evaluate_predictions(model, tokenizer, batches)[1] == [True, True]
    prefix = "onze plus trente-cinq égale "
    assert predict(model, tokenizer, prefix + "quarante-sept") == Prediction(
        "quarante-six", True, False
    )
    assert predict(model, tokenizer, prefix + "quarante-six").matches_claim is True
    unfinished = ScriptedModel(terminate=False)
    assert evaluate_predictions(unfinished, tokenizer, batches)[1] == [False, False]
    predicted = predict(unfinished, tokenizer, prefix + "quarante-six")
    assert predicted.text.startswith("un")
    assert predicted.terminated is False
    assert predicted.matches_claim is False


def test_checkpoint_preserves_model_and_vocabulary(tokenizer, tmp_path):
    config = Config.from_tokenizer(tokenizer)
    model = make_model(config)
    model.eval()
    source, prefix, _ = next(iter(make_loader(EXAMPLES, tokenizer)))
    config_id, run_id = save_run(
        model, config, history=[], metrics={"best_epoch": 1}, base_dir=tmp_path,
    )
    loaded, loaded_config, results = load_run(
        f"{config_id}/run_{run_id:03d}", tokenizer, tmp_path,
    )
    assert loaded_config == config
    assert results["metrics"]["best_epoch"] == 1
    torch.testing.assert_close(model(source, prefix), loaded(source, prefix))
