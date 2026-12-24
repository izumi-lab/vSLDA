from __future__ import annotations

import pickle

import numpy as np
import pytest

from src.baselines.models.ctm import _bow_inputs, _fit_token_bow
from src.baselines.params import CtmParams, parse_ctm_params
from src.data.preprocessing import PreprocessedDocument


def _doc(tokens: list[str]) -> PreprocessedDocument:
    return PreprocessedDocument(
        raw_text=" ".join(tokens),
        sentences_raw=[" ".join(tokens)],
        sentences_tokenized=[tokens],
        sentences_joined=[" ".join(tokens)],
        document_tokens=tokens,
    )


class _Prep:
    """Stand-in with the attributes and ``load`` of TopicModelDataPreparation."""

    def __init__(self) -> None:
        self.vocab: list[str] = []
        self.id2token: dict[int, str] = {}
        self.vectorizer = None

    def load(self, contextual, bow, id2token):
        return {"contextual": contextual, "bow": bow, "id2token": id2token}


def test_token_bow_keeps_single_characters_and_case_and_applies_filters() -> None:
    params = CtmParams(
        use_custom_embeddings=True,
        bow_vocabulary="tokens",
        bow_min_df=2,
        bow_max_df=0.7,
        bow_exclude_tokens=("<NUM>",),
    )
    docs = [
        _doc(["株", "リスク", "為替", "<NUM>", "の", "IT"]),
        _doc(["株", "リスク", "金利", "<NUM>", "の", "IT"]),
        _doc(["株", "為替", "金利", "<NUM>", "の"]),
        _doc(["株", "の", "原材料"]),
    ]
    prep = _Prep()
    bow_docs = _bow_inputs(docs, params)
    dataset = _fit_token_bow(
        prep,
        bow_docs=bow_docs,
        contextual_embeddings=np.zeros((4, 3), dtype=np.float32),
        params=params,
    )
    # "株" and "の" are in all four documents (> 70 %), "原材料" in one (< 2),
    # "<NUM>" is excluded; one-character and upper-case words survive.
    assert sorted(prep.vocab) == ["IT", "リスク", "為替", "金利"]
    assert dataset["bow"].shape == (4, 4)
    assert dataset["id2token"] == dict(enumerate(prep.vocab))
    transformed = prep.vectorizer.transform([["為替", "為替", "株", "未知"]])
    column = list(prep.vocab).index("為替")
    assert transformed.toarray()[0, column] == 2
    assert transformed.sum() == 2
    # tp.pkl is pickled with the vectorizer inside.
    restored = pickle.loads(pickle.dumps(prep.vectorizer))
    assert list(restored.get_feature_names_out()) == list(prep.vocab)


def test_single_character_word_is_kept_in_the_vocabulary() -> None:
    params = CtmParams(use_custom_embeddings=True, bow_vocabulary="tokens")
    prep = _Prep()
    _fit_token_bow(
        prep,
        bow_docs=[["株", "a"], ["株", "b"]],
        contextual_embeddings=np.zeros((2, 2), dtype=np.float32),
        params=params,
    )
    assert sorted(prep.vocab) == ["a", "b", "株"]


def test_library_mode_reads_lexical_text() -> None:
    docs = [_doc(["alpha", "beta"])]
    assert _bow_inputs(docs, CtmParams()) == ["alpha beta"]


def test_bow_options_are_parsed_and_validated() -> None:
    params = parse_ctm_params(
        {
            "use_custom_embeddings": True,
            "bow_vocabulary": "tokens",
            "bow_min_df": 3,
            "bow_max_df": 0.7,
            "bow_exclude_tokens": ["<NUM>"],
        }
    )
    assert params.bow_vocabulary == "tokens"
    assert params.bow_min_df == 3
    assert params.bow_max_df == 0.7
    assert params.bow_exclude_tokens == ("<NUM>",)
    assert parse_ctm_params({}).bow_vocabulary == "library"
    with pytest.raises(ValueError):
        parse_ctm_params({"bow_vocabulary": "spacy"})
    with pytest.raises(ValueError):
        parse_ctm_params({"bow_min_df": 3})
    with pytest.raises(ValueError):
        parse_ctm_params({"use_custom_embeddings": False, "bow_vocabulary": "tokens"})
    with pytest.raises(ValueError):
        parse_ctm_params(
            {"use_custom_embeddings": True, "bow_vocabulary": "tokens", "bow_max_df": 0}
        )


def test_new_options_at_default_do_not_change_the_run_identity() -> None:
    from src.baselines.params import (
        baseline_params_to_options,
        baseline_params_to_variant,
        drop_added_defaults,
    )

    params = CtmParams(use_custom_embeddings=True)
    variant = baseline_params_to_variant(params)
    assert "bow_" not in variant
    kept = drop_added_defaults(baseline_params_to_options(params))
    assert not any(key.startswith("bow_") for key in kept)
    changed = CtmParams(
        use_custom_embeddings=True, bow_vocabulary="tokens", bow_min_df=3
    )
    assert "bow_min_df=3" in baseline_params_to_variant(changed)
    assert "bow_vocabulary=tokens" in baseline_params_to_variant(changed)
