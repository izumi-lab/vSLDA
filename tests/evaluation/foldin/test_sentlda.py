from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from src.core.artifacts import load_artifact_pickle, load_json, save_pickle
from src.evaluation.foldin.artifacts import (
    FoldInLayout,
    compute_foldin_from_likelihoods,
    condition_fingerprint_of,
    doc_topic_filename,
    expected_counts_filename,
    foldin_is_current,
    write_foldin_artifacts,
)
from src.evaluation.foldin.runner import run_vmf_foldin_theta
from src.evaluation.foldin.sentlda import (
    compute_sentlda_foldin_for_run,
    load_sentence_corpus,
    sentlda_foldin_fingerprint,
    sentlda_vocabulary_fingerprint,
)
from src.evaluation.word_based.topic_assignment import CollapsedFoldInConfig
from src.evaluation.word_based.topic_word_runtime import (
    sentlda_sentence_log_likelihoods,
)
from tests.evaluation.foldin.conftest import write_baseline_pointer, write_sentlda_run

# Sentences per document of the toy run: ["alpha alpha", "beta"], ["gamma delta"],
# ["alpha gamma"]; the fixture's count matrices are made consistent with them.
TRAIN_COUNTS = np.asarray([[2, 0], [0, 1], [1, 0]], dtype=np.int64)
TEST_COUNTS = np.asarray([[1, 1], [0, 1], [0, 1]], dtype=np.int64)
CONFIG = CollapsedFoldInConfig(burn_in_sweeps=5, retained_samples=10, random_seed=3)


def _consistent_run(archive_dir: Path) -> Path:
    save_pickle(TRAIN_COUNTS, archive_dir / "params" / "table_counts_per_doc.pkl")
    save_pickle(TEST_COUNTS, archive_dir / "infer" / "cat.pkl")
    return archive_dir


def _sentlda_run(tmp_path: Path) -> Path:
    return _consistent_run(write_sentlda_run(tmp_path / "sent"))


def test_sentlda_foldin_is_the_shared_estimator_on_the_frozen_counts(
    tmp_path: Path,
) -> None:
    run_dir = _sentlda_run(tmp_path)
    result = compute_sentlda_foldin_for_run(
        run_dir,
        split="train",
        dataset="dummy",
        data_run="default",
        category="cat",
        foldin_config=CONFIG,
    )
    corpus = load_sentence_corpus(run_dir, split="train")
    likelihoods, alpha, _ = sentlda_sentence_log_likelihoods(
        condition_dir=run_dir, documents=corpus.documents
    )
    direct = compute_foldin_from_likelihoods(
        likelihoods,
        alpha,
        split="train",
        config=CONFIG,
        encoder_fp=sentlda_vocabulary_fingerprint(run_dir),
        corpus_sha1=corpus.sentence_sha1,
        condition_fp=condition_fingerprint_of(run_dir),
        dataset="dummy",
        data_run="default",
        category="cat",
        model="sentlda",
        layout=FoldInLayout.for_model("sentlda", category="cat"),
    )
    assert np.array_equal(result.expected_counts, direct.expected_counts)
    assert result.fingerprint == direct.fingerprint
    assert result.fingerprint == sentlda_foldin_fingerprint(
        run_dir, split="train", config=CONFIG
    )
    counts = result.expected_counts
    # Every sentence is assigned, as in training: the totals are the sentence counts.
    assert np.allclose(counts.sum(axis=1), [2.0, 1.0, 1.0])
    # Topic 0 holds alpha/beta, topic 1 gamma/delta.
    assert counts[0, 0] > 1.9 and counts[1, 1] > 0.9
    assert result.metadata["model"] == "sentlda"


def test_sentlda_foldin_is_written_in_the_baseline_layout(tmp_path: Path) -> None:
    run_dir = _sentlda_run(tmp_path)
    for split in ("train", "test"):
        result = compute_sentlda_foldin_for_run(
            run_dir,
            split=split,
            dataset="dummy",
            data_run="default",
            category="cat",
            foldin_config=CONFIG,
        )
        write_foldin_artifacts(run_dir, result=result)
        layout = FoldInLayout.for_model("sentlda", category="cat")
        assert foldin_is_current(
            run_dir, split=split, fingerprint=result.fingerprint, layout=layout
        )
        assert (run_dir / doc_topic_filename(split, layout)).exists()
    stored = load_artifact_pickle(
        run_dir / "params" / "cat_doc_topic_foldin_counts.pkl"
    )
    assert np.asarray(stored).shape == (3, 2)
    assert (run_dir / "infer" / "cat_doc_topic_foldin_counts.pkl").exists()
    assert (run_dir / "foldin_meta.json").exists()


def test_sentlda_foldin_rejects_counts_that_disagree_with_the_run(
    tmp_path: Path,
) -> None:
    run_dir = write_sentlda_run(tmp_path / "sent")  # third row counts 2 for 1 sentence
    with pytest.raises(ValueError, match="sentence totals"):
        compute_sentlda_foldin_for_run(
            run_dir,
            split="train",
            dataset="dummy",
            data_run="default",
            category="cat",
            foldin_config=CONFIG,
        )


def test_runner_writes_sentlda_runs_and_skips_current_ones(tmp_path: Path) -> None:
    baseline_root = tmp_path / "baselines"
    pointer_path = write_baseline_pointer(baseline_root, model="sentlda")
    archive_dir = Path(load_json(pointer_path)["archive_dir"])
    _consistent_run(archive_dir)

    def run(summary: Path) -> list[dict[str, str]]:
        path = run_vmf_foldin_theta(
            model="sentlda",
            datasets=["dummy"],
            splits=["train"],
            foldin_config=CONFIG,
            results_root=baseline_root,
            summary_path=summary,
        )
        with path.open(newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))

    first = run(tmp_path / "s1.csv")
    assert [(row["model"], row["status"]) for row in first] == [("sentlda", "computed")]
    assert first[0]["total_sentences"] == "4"
    assert (
        archive_dir
        / expected_counts_filename(
            "train", FoldInLayout.for_model("sentlda", category="cat")
        )
    ).exists()
    second = run(tmp_path / "s2.csv")
    assert [row["status"] for row in second] == ["skipped"]
