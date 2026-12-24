from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.core.artifacts import save_json, save_pickle
from src.data.preprocessing import PreprocessedDocument
from src.evaluation.topic_pairs.inputs import CachedEmbeddings

# Two documents of two and one sentence; document three is empty. Three
# embedding dimensions, two topics: sentences along e1 belong to topic 0,
# sentences along e2 to topic 1.
TOY_SENTENCES: list[list[str]] = [["s0 a", "s1 b"], ["s2 c"], []]
TOY_EMBEDDINGS = np.asarray(
    [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32
)
TOY_ALPHA = np.asarray([0.5, 0.25], dtype=np.float64)
ENCODER_CONFIG = {
    "model_name": "toy-encoder",
    "embedding_variant": "minilm",
    "strip_terminal_normalize": True,
    "pre_normalize_transform": "none",
}


def make_document(sentences: list[str]) -> PreprocessedDocument:
    tokenized = [sentence.split() for sentence in sentences]
    return PreprocessedDocument(
        raw_text=" ".join(sentences),
        sentences_raw=list(sentences),
        sentences_tokenized=tokenized,
        sentences_joined=[" ".join(tokens) for tokens in tokenized],
        document_tokens=[token for tokens in tokenized for token in tokens],
    )


def write_vmf_run(
    archive_dir: Path,
    *,
    condition_fingerprint: str = "cond-fp",
    sentences: list[list[str]] | None = None,
    num_topics: int = 2,
    with_metadata: bool = True,
) -> Path:
    """A minimal vMF run directory: metadata, both splits' corpora, doc_topic_test."""

    docs = sentences if sentences is not None else TOY_SENTENCES
    archive_dir.mkdir(parents=True, exist_ok=True)
    if with_metadata:
        (archive_dir / "metadata.json").write_text(
            json.dumps(
                {
                    "condition_fingerprint": condition_fingerprint,
                    "encoder_config": ENCODER_CONFIG,
                }
            ),
            encoding="utf-8",
        )
    documents = [make_document(item) for item in docs]
    save_pickle(documents, archive_dir / "train_preprocessed.pkl")
    save_pickle(documents, archive_dir / "test_preprocessed.pkl")
    (archive_dir / "preprocessing_selection.json").write_text(
        json.dumps(
            {
                "train": {"raw_doc_indices": list(range(len(documents)))},
                "test": {"raw_doc_indices": list(range(len(documents)))},
            }
        ),
        encoding="utf-8",
    )
    save_pickle(
        np.full((len(documents), num_topics), 1.0 / num_topics),
        archive_dir / "doc_topic_test.pkl",
    )
    return archive_dir


def toy_embeddings(
    corpus, *, cache_dir: Path, encoder_fp: str = "fp"
) -> CachedEmbeddings:
    """Raw embeddings of the toy sentences, shaped like the corpus."""

    total = corpus.num_sentences
    values = np.zeros((total, 3), dtype=np.float32)
    for index in range(total):
        values[index] = TOY_EMBEDDINGS[index % TOY_EMBEDDINGS.shape[0]]
    return CachedEmbeddings(
        embeddings=values,
        doc_offsets=np.asarray(corpus.doc_offsets, dtype=np.int64),
        manifest={
            "sentence_sha1": corpus.sentence_sha1,
            "encoder_fingerprint": encoder_fp,
        },
        cache_dir=cache_dir,
        cache_hit=False,
    )


def toy_log_likelihoods(condition_dir: Path, encoded_documents):
    """Frozen-model stand-in: topic 0 likes e1, topic 1 likes e2, strongly."""

    blocks = []
    for block in encoded_documents:
        values = np.asarray(block, dtype=np.float64)
        scores = np.stack([values[:, 0], values[:, 1]], axis=1) * 8.0
        blocks.append(scores)
    return blocks, TOY_ALPHA.copy()


def write_vmf_pointer(
    results_root: Path,
    *,
    dataset: str = "dummy",
    category: str = "cat",
    display_key: str,
    parameter_variant: str | None = None,
    with_metadata: bool = True,
) -> Path:
    """A vMF run under ``results_root`` (the ``experiments`` layout) with its
    ``latest/.../CURRENT.json`` pointer; returns the pointer path."""

    archive_dir = (
        results_root
        / dataset
        / "default"
        / "vmf_sentence_lda"
        / "archive"
        / "2026-01-01"
        / category
        / display_key
        / "vmf_exec"
    )
    write_vmf_run(archive_dir, with_metadata=with_metadata)
    if with_metadata:
        # Real metadata carries the run's axes; ``pointer_from_condition_dir``
        # reads them when no CURRENT.json is involved.
        import re

        match = re.match(r"^k(\d+)_it(\d+)", display_key)
        assert match is not None
        metadata_path = archive_dir / "metadata.json"
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        payload["axes"] = {
            "dataset": dataset,
            "data_run": "default",
            "category": category,
            "num_topics": int(match.group(1)),
            "iteration": int(match.group(2)),
            "embedding_variant": "minilm",
        }
        if parameter_variant is not None:
            payload["parameter_variant"] = parameter_variant
        metadata_path.write_text(json.dumps(payload), encoding="utf-8")
    pointer_path = (
        results_root
        / dataset
        / "default"
        / "vmf_sentence_lda"
        / "latest"
        / category
        / display_key
        / "CURRENT.json"
    )
    payload = {
        "schema": "latest_result_pointer",
        "schema_version": 1,
        "task": "vmf_experiment",
        "display_key": display_key,
        "dataset": dataset,
        "data_run": "default",
        "category": category,
        "archive_dir": str(archive_dir),
        "started_at": "2026-01-01T00:00:00+00:00",
        "execution_id": "vmf_exec",
        "condition_fingerprint": "cond-fp",
        "embedding_variant": "minilm",
        "artifacts": {
            "train_path": "doc_topic_train.pkl",
            "infer_path": "doc_topic_test.pkl",
        },
    }
    if parameter_variant is not None:
        payload["parameter_variant"] = parameter_variant
    save_json(payload, pointer_path)
    return pointer_path


# Minimal SentenceLDA / gensim LDA runs in the baseline layout.
SENTLDA_VOCABULARY: dict[str, int] = {"alpha": 0, "beta": 1, "gamma": 2, "delta": 3}


def _baseline_metadata(
    *,
    dataset: str,
    category: str,
    condition_fingerprint: str,
    num_topics: int,
    train_csvs: list[str],
    test_csvs: list[str],
) -> dict:
    return {
        "schema": "baseline_artifact_metadata",
        "dataset": dataset,
        "data_run": "default",
        "category": category,
        "num_topics": num_topics,
        "iteration": 0,
        "condition_fingerprint": condition_fingerprint,
        "language": "english",
        "delimiter": " / ",
        "segmenter": "delimiter",
        "tokenizer": "default",
        "text_column": "data",
        "target_column": "target_str",
        "targets": [category],
        "train_csvs": train_csvs,
        "test_csvs": test_csvs,
    }


def write_sentlda_run(
    archive_dir: Path,
    *,
    dataset: str = "dummy",
    category: str = "cat",
    condition_fingerprint: str = "sent-fp",
    sentences: list[list[str]] | None = None,
    train_csvs: list[str] | None = None,
    test_csvs: list[str] | None = None,
) -> Path:
    """A minimal SentenceLDA run: frozen state over a four-word vocabulary,
    both splits' corpora and the saved doc-topic matrices (two topics)."""

    from src.baselines.models.sentlda import SentLdaModelState

    docs = (
        sentences
        if sentences is not None
        else [["alpha alpha", "beta"], ["gamma delta"], ["alpha gamma"]]
    )
    documents = [make_document(item) for item in docs]
    params_dir = archive_dir / "params"
    infer_dir = archive_dir / "infer"
    params_dir.mkdir(parents=True, exist_ok=True)
    infer_dir.mkdir(parents=True, exist_ok=True)
    save_json(
        _baseline_metadata(
            dataset=dataset,
            category=category,
            condition_fingerprint=condition_fingerprint,
            num_topics=2,
            train_csvs=train_csvs or [],
            test_csvs=test_csvs or [],
        ),
        archive_dir / "metadata.json",
    )
    topic_word_counts = np.asarray([[20, 20, 0, 0], [0, 0, 20, 20]], dtype=np.int64)
    state = SentLdaModelState(
        num_topics=2,
        vocab_size=4,
        alpha=0.5,
        beta=0.1,
        vocabulary=dict(SENTLDA_VOCABULARY),
        topic_word_counts=topic_word_counts,
        topic_total_words=topic_word_counts.sum(axis=1),
        doc_sentence_topic_counts=np.zeros((len(documents), 2), dtype=np.int64),
    )
    save_pickle(state, params_dir / "model_state.pkl")
    save_json(
        {"num_topics": 2, "vocab_size": 4, "alpha": 0.5, "beta": 0.1},
        params_dir / "params.json",
    )
    for split_dir in (params_dir, infer_dir):
        save_pickle(documents, split_dir / "preprocessed_corpus.pkl")
        save_json(
            {"raw_doc_indices": list(range(len(documents)))},
            split_dir / "preprocessing_selection.json",
        )
    save_pickle(
        np.asarray([[2, 0], [0, 1], [1, 1]], dtype=np.int64)[: len(documents)],
        params_dir / "table_counts_per_doc.pkl",
    )
    save_pickle(
        np.asarray([[1, 0], [0, 1], [0, 0]], dtype=np.int64)[: len(documents)],
        infer_dir / f"{category}.pkl",
    )
    return archive_dir


def write_bleilda_run(
    archive_dir: Path,
    *,
    dataset: str = "dummy",
    category: str = "cat",
    condition_fingerprint: str = "lda-fp",
    train_csvs: list[str] | None = None,
    test_csvs: list[str] | None = None,
) -> Path:
    """A minimal gensim LDA run: a two-topic model trained on three tiny
    documents, saved as ``params/model.gensim`` with the baseline layout."""

    from gensim.corpora import Dictionary
    from gensim.models.ldamodel import LdaModel

    docs = [["alpha alpha beta"], ["gamma gamma delta"], ["alpha gamma"]]
    documents = [make_document(item) for item in docs]
    tokens = [doc.document_tokens for doc in documents]
    dictionary = Dictionary(tokens)
    corpus = [dictionary.doc2bow(text) for text in tokens]
    model = LdaModel(
        corpus, num_topics=2, id2word=dictionary, passes=2, iterations=5, random_state=0
    )
    params_dir = archive_dir / "params"
    infer_dir = archive_dir / "infer"
    params_dir.mkdir(parents=True, exist_ok=True)
    infer_dir.mkdir(parents=True, exist_ok=True)
    model.save((params_dir / "model.gensim").as_posix())
    save_json(
        _baseline_metadata(
            dataset=dataset,
            category=category,
            condition_fingerprint=condition_fingerprint,
            num_topics=2,
            train_csvs=train_csvs or [],
            test_csvs=test_csvs or [],
        ),
        archive_dir / "metadata.json",
    )
    theta = np.zeros((len(documents), 2))
    for row, topics in enumerate(model.get_document_topics(corpus)):
        for topic, value in topics:
            theta[row, topic] = value
    save_pickle(theta, params_dir / "lda_comp.pkl")
    save_pickle(theta, infer_dir / f"{category}.pkl")
    for split_dir in (params_dir, infer_dir):
        save_pickle(documents, split_dir / "preprocessed_corpus.pkl")
        save_json(
            {"raw_doc_indices": list(range(len(documents)))},
            split_dir / "preprocessing_selection.json",
        )
    return archive_dir


def write_baseline_pointer(
    baseline_root: Path,
    *,
    model: str,
    dataset: str = "dummy",
    category: str = "cat",
    display_key: str = "k2_it0",
    condition_fingerprint: str | None = None,
    **run_kwargs,
) -> Path:
    """A baseline run under ``baseline_root`` (the ``results/baselines`` layout)
    with its ``latest/.../CURRENT.json`` pointer; returns the pointer path."""

    writers = {"sentlda": write_sentlda_run, "bleilda": write_bleilda_run}
    archive_dir = (
        baseline_root
        / dataset
        / "default"
        / model
        / "archive"
        / "2026-01-01"
        / category
        / display_key
        / "baseline_exec"
    )
    fingerprint = condition_fingerprint or f"{model}-fp"
    writers[model](
        archive_dir,
        dataset=dataset,
        category=category,
        condition_fingerprint=fingerprint,
        **run_kwargs,
    )
    pointer_path = (
        baseline_root
        / dataset
        / "default"
        / model
        / "latest"
        / category
        / display_key
        / "CURRENT.json"
    )
    save_json(
        {
            "schema": "latest_result_pointer",
            "schema_version": 1,
            "task": "baseline_experiment",
            "display_key": display_key,
            "dataset": dataset,
            "data_run": "default",
            "category": category,
            "archive_dir": str(archive_dir),
            "condition_fingerprint": fingerprint,
            "artifacts": {},
        },
        pointer_path,
    )
    return pointer_path
