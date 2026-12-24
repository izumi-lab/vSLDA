from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from src.core.artifacts import load_artifact_pickle, load_json
from src.evaluation.foldin.artifacts import (
    EXTERNAL_SPLIT,
    FOLDIN_MODELS,
    FoldInLayout,
    doc_topic_filename,
    expected_counts_filename,
    foldin_is_current,
    write_foldin_artifacts,
)
from src.evaluation.foldin.bleilda import (
    compute_lda_foldin,
    compute_lda_foldin_for_run,
    lda_foldin_fingerprint,
    lda_frozen_parameters,
    lda_token_log_likelihoods,
    lda_vocabulary_fingerprint,
    load_lda_model,
    load_lda_token_corpus,
    validate_lda_estimator,
)
from src.evaluation.foldin.runner import normalize_foldin_model, run_vmf_foldin_theta
from src.evaluation.word_based.topic_assignment import CollapsedFoldInConfig
from tests.evaluation.foldin.conftest import write_baseline_pointer, write_bleilda_run

# Tokens per document of the toy run: "alpha alpha beta", "gamma gamma delta",
# "alpha gamma" (every token is in the model vocabulary).
TOKENS_PER_DOC = [3, 3, 2]
CONFIG = CollapsedFoldInConfig(burn_in_sweeps=5, retained_samples=10, random_seed=3)


def _foldin(run_dir: Path, *, split: str = "train", **kwargs):
    return compute_lda_foldin_for_run(
        run_dir,
        split=split,
        dataset="dummy",
        data_run="default",
        category="cat",
        foldin_config=CONFIG,
        **kwargs,
    )


def test_bleilda_is_a_run_dir_foldin_model() -> None:
    assert "bleilda" in FOLDIN_MODELS
    assert normalize_foldin_model("bleilda") == "bleilda"
    assert normalize_foldin_model("lda") == "bleilda"
    layout = FoldInLayout.for_model("bleilda", category="cat")
    assert doc_topic_filename("train", layout) == "params/cat_doc_topic_foldin.pkl"
    assert expected_counts_filename("test", layout) == (
        "infer/cat_doc_topic_foldin_counts.pkl"
    )
    assert validate_lda_estimator("FoldIn") == "foldin"
    assert validate_lda_estimator("variational") == "variational"
    with pytest.raises(ValueError, match="LDA theta estimator"):
        validate_lda_estimator("cutoff")


def test_likelihood_table_is_the_frozen_log_phi(tmp_path: Path) -> None:
    run_dir = write_bleilda_run(tmp_path / "lda")
    lda = load_lda_model(run_dir)
    parameters = lda_frozen_parameters(lda)
    assert parameters.num_topics == 2
    assert np.allclose(parameters.alpha, np.asarray(lda.alpha, dtype=np.float64))
    corpus = load_lda_token_corpus(run_dir, split="train")
    table, type_ids, words = lda_token_log_likelihoods(corpus.documents, parameters)
    assert words == ["alpha", "beta", "gamma", "delta"]
    phi = np.asarray(lda.get_topics(), dtype=np.float64)
    for row, word in enumerate(words):
        assert np.allclose(np.exp(table[row]), phi[:, lda.id2word.token2id[word]])
    assert [ids.tolist() for ids in type_ids] == [[0, 0, 1], [2, 2, 3], [0, 2]]
    # Out-of-vocabulary tokens are dropped, as doc2bow drops them.
    oov_table, oov_ids, oov_words = lda_token_log_likelihoods(
        [["alpha", "unknown", "alpha"]], parameters
    )
    assert oov_words == ["alpha"] and oov_ids[0].tolist() == [0, 0]
    assert oov_table.shape == (1, 2)


def test_foldin_counts_sum_to_the_tokens_and_theta_is_smoothed(tmp_path: Path) -> None:
    run_dir = write_bleilda_run(tmp_path / "lda")
    result = _foldin(run_dir)
    assert result.num_units.tolist() == TOKENS_PER_DOC
    assert np.allclose(result.expected_counts.sum(axis=1), TOKENS_PER_DOC)
    assert np.allclose(result.theta.sum(axis=1), 1.0)
    assert np.all(result.theta > 0.0)
    alpha = result.alpha
    expected_theta = (result.expected_counts + alpha) / (
        np.asarray(TOKENS_PER_DOC, dtype=np.float64)[:, None] + alpha.sum()
    )
    assert np.allclose(result.theta, expected_theta)
    meta = result.metadata
    assert meta["model"] == "bleilda"
    assert meta["assignment_unit_type"] == "token"
    assert meta["num_covered_word_types"] == 4
    assert meta["encoder_fingerprint"] == lda_vocabulary_fingerprint(
        ["alpha", "beta", "gamma", "delta"]
    )
    assert result.fingerprint == lda_foldin_fingerprint(
        run_dir, split="train", config=CONFIG
    )
    # Deterministic for the seed; the chunking is part of the fingerprint.
    again = _foldin(run_dir)
    assert np.array_equal(again.expected_counts, result.expected_counts)
    assert lda_foldin_fingerprint(
        run_dir, split="train", config=CONFIG, chunk_docs=1
    ) != lda_foldin_fingerprint(run_dir, split="train", config=CONFIG)


def test_external_split_reproduces_the_run_split(tmp_path: Path) -> None:
    run_dir = write_bleilda_run(tmp_path / "lda")
    corpus = load_lda_token_corpus(run_dir, split="train")
    parameters = lda_frozen_parameters(load_lda_model(run_dir))
    run_result = _foldin(run_dir)
    external = compute_lda_foldin(
        documents=corpus.documents,
        parameters=parameters,
        split=EXTERNAL_SPLIT,
        dataset="dummy",
        data_run="default",
        category="cat",
        condition_fp="lda-fp",
        foldin_config=CONFIG,
    )
    assert external.split == EXTERNAL_SPLIT
    assert np.array_equal(external.expected_counts, run_result.expected_counts)
    with pytest.raises(ValueError):
        write_foldin_artifacts(tmp_path / "x", result=external)


def test_row_count_mismatch_fails(tmp_path: Path) -> None:
    from src.core.artifacts import save_pickle

    run_dir = write_bleilda_run(tmp_path / "lda")
    save_pickle(np.zeros((2, 2)), run_dir / "params" / "lda_comp.pkl")
    with pytest.raises(ValueError, match="rows"):
        _foldin(run_dir)


def test_runner_writes_bleilda_runs_and_skips_current_ones(tmp_path: Path) -> None:
    baseline_root = tmp_path / "baselines"
    pointer_path = write_baseline_pointer(baseline_root, model="bleilda")
    archive_dir = Path(load_json(pointer_path)["archive_dir"])

    def run(summary: Path) -> list[dict[str, str]]:
        path = run_vmf_foldin_theta(
            model="lda",
            datasets=["dummy"],
            splits=["train", "test"],
            foldin_config=CONFIG,
            results_root=baseline_root,
            summary_path=summary,
        )
        with path.open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    first = run(tmp_path / "s1.csv")
    assert [(row["model"], row["split"], row["status"]) for row in first] == [
        ("bleilda", "train", "computed"),
        ("bleilda", "test", "computed"),
    ]
    assert first[0]["total_sentences"] == str(sum(TOKENS_PER_DOC))
    layout = FoldInLayout.for_model("bleilda", category="cat")
    counts = np.asarray(
        load_artifact_pickle(archive_dir / expected_counts_filename("train", layout))
    )
    assert np.allclose(counts.sum(axis=1), TOKENS_PER_DOC)
    assert np.array_equal(counts, _foldin(archive_dir).expected_counts)
    assert foldin_is_current(
        archive_dir,
        split="test",
        fingerprint=lda_foldin_fingerprint(archive_dir, split="test", config=CONFIG),
        layout=layout,
    )
    pointer = load_json(pointer_path)
    assert pointer["artifacts"]["train_doc_topic_foldin_counts"] == (
        "params/cat_doc_topic_foldin_counts.pkl"
    )
    second = run(tmp_path / "s2.csv")
    assert [row["status"] for row in second] == ["skipped", "skipped"]
