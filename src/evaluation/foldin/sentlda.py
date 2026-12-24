"""Collapsed fold-in document-topic distributions of one SentenceLDA run.

SentenceLDA estimates the document-topic distribution of a training document
from the sentence-topic counts of its final Gibbs sweep
(``params/table_counts_per_doc.pkl``, a single hard sample) and that of a
held-out document from the counts of the last sweep of its inference chain
(``infer/<category>.pkl``). This module re-estimates both splits with the
estimator of the vMF Sentence LDA fold-in (:mod:`.theta`): the frozen
topic-word counts give each sentence the multinomial log likelihood
``sum_w n_sw log phi_kw`` under every topic
(:func:`~src.evaluation.word_based.topic_word_runtime.sentlda_sentence_log_likelihoods`,
the same likelihoods the external-corpus estimator uses), and the collapsed
fold-in (frozen topics, Rao-Blackwellized conditionals averaged over the
retained sweeps) gives the expected counts ``E[n_dk]``. The two sentence-level
models are then compared on the same estimator.

The artifacts follow the baseline layout of :mod:`.mvtm`:
``params/<category>_doc_topic_foldin.pkl`` and ``..._foldin_counts.pkl`` for
the training split, the same names under ``infer/`` for the held-out split,
and ``foldin_meta.json`` in the run directory.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from src.core.artifacts import load_artifact_pickle
from src.evaluation.foldin.artifacts import (
    FoldInLayout,
    FoldInRunResult,
    compute_foldin_from_likelihoods,
    condition_fingerprint_of,
    foldin_fingerprint,
)
from src.evaluation.word_based.topic_assignment import CollapsedFoldInConfig
from src.evaluation.word_based.topic_word_runtime import (
    _load_documents_and_ids,
    sentlda_sentence_log_likelihoods,
)

MODEL = "sentlda"
ASSIGNMENT_UNIT_TYPE = "sentence"
PARAMS_DIRNAME = "params"
INFER_DIRNAME = "infer"
MODEL_STATE_FILENAME = "model_state.pkl"


@dataclass(frozen=True)
class SentenceCorpus:
    """The preprocessed documents of one split of a SentenceLDA run."""

    condition_dir: Path
    split: str
    documents: list[Any]
    raw_doc_indices: list[int]
    sentence_sha1: str

    @property
    def num_documents(self) -> int:
        return len(self.documents)


def tokenized_sentence_fingerprint(documents: Iterable[Any]) -> str:
    """sha1 of the tokenized sentences of a preprocessed corpus (order matters).

    SentenceLDA observes ``sentences_tokenized``, so its fold-in inputs are
    identified by them (the counterpart of ``token_corpus_fingerprint``).
    """

    digest = hashlib.sha1()
    for document in documents:
        for sentence in getattr(document, "sentences_tokenized", ()):
            digest.update("\x1f".join(str(token) for token in sentence).encode("utf-8"))
            digest.update(b"\x1d")
        digest.update(b"\x1e")
    return digest.hexdigest()


def load_sentence_corpus(condition_dir: Path, *, split: str) -> SentenceCorpus:
    """``params/`` (train) or ``infer/`` (test) ``preprocessed_corpus.pkl`` with its selection."""

    condition_dir = Path(condition_dir)
    documents, raw_ids = _load_documents_and_ids(
        model=MODEL, condition_dir=condition_dir, split=split
    )
    return SentenceCorpus(
        condition_dir=condition_dir,
        split=split,
        documents=list(documents),
        raw_doc_indices=[int(value) for value in raw_ids],
        sentence_sha1=tokenized_sentence_fingerprint(documents),
    )


def sentlda_vocabulary_fingerprint(condition_dir: Path) -> str:
    """The SentenceLDA counterpart of the encoder fingerprint: the model vocabulary.

    The digest covers the vocabulary and the count shape only, so any estimator
    that reads the same frozen state names the vocabulary alike.
    """

    state = load_artifact_pickle(
        Path(condition_dir) / PARAMS_DIRNAME / MODEL_STATE_FILENAME
    )
    digest = hashlib.sha1()
    for word in sorted(str(key) for key in state.vocabulary):
        digest.update(word.encode("utf-8"))
        digest.update(b"\x1f")
    return digest.hexdigest()[:16]


def sentlda_foldin_fingerprint(
    condition_dir: Path,
    *,
    split: str,
    config: CollapsedFoldInConfig,
    corpus: SentenceCorpus | None = None,
) -> str:
    """The fingerprint the split's artifacts must carry to be current."""

    corpus = corpus or load_sentence_corpus(condition_dir, split=split)
    return foldin_fingerprint(
        config=config,
        encoder_fp=sentlda_vocabulary_fingerprint(condition_dir),
        corpus_sha1=corpus.sentence_sha1,
        condition_fp=condition_fingerprint_of(condition_dir),
    )


def _existing_doc_topic(
    condition_dir: Path, *, split: str, category: str
) -> np.ndarray | None:
    path = (
        Path(condition_dir) / PARAMS_DIRNAME / "table_counts_per_doc.pkl"
        if split == "train"
        else Path(condition_dir) / INFER_DIRNAME / f"{category}.pkl"
    )
    if not path.exists():
        return None
    values = np.asarray(load_artifact_pickle(path), dtype=np.float64)
    return values if values.ndim == 2 else None


def compute_sentlda_foldin(
    condition_dir: Path,
    *,
    documents: Sequence[Any],
    split: str,
    dataset: str,
    data_run: str,
    category: str,
    condition_fp: str,
    corpus_sha1: str | None = None,
    foldin_config: CollapsedFoldInConfig | None = None,
    extra_metadata: Mapping[str, Any] | None = None,
    timing: Mapping[str, float] | None = None,
) -> FoldInRunResult:
    """The fold-in of one split of ``documents`` under the run's saved model state.

    Shared by the post-hoc command and the training run, which has no
    ``metadata.json`` yet and passes ``condition_fp`` itself, so that both agree
    bit for bit and the command recognizes the training artifacts as current.

    The stored corpus holds the sentences the sampler kept (each with at least
    one in-vocabulary word), so the expected counts sum to the same sentence
    totals as the run's own count matrix, which is checked.
    """

    condition_dir = Path(condition_dir)
    timings: dict[str, float] = dict(timing or {})
    started = time.perf_counter()
    likelihoods, alpha, _vocabulary = sentlda_sentence_log_likelihoods(
        condition_dir=condition_dir, documents=documents
    )
    timings["log_likelihood_sec"] = time.perf_counter() - started
    result = compute_foldin_from_likelihoods(
        likelihoods,
        alpha,
        split=split,
        config=foldin_config,
        encoder_fp=sentlda_vocabulary_fingerprint(condition_dir),
        corpus_sha1=(
            corpus_sha1
            if corpus_sha1 is not None
            else tokenized_sentence_fingerprint(documents)
        ),
        condition_fp=condition_fp,
        dataset=dataset,
        data_run=data_run,
        category=category,
        encoder_model_name=None,
        extra_metadata=extra_metadata,
        timing=timings,
        model=MODEL,
        layout=FoldInLayout.for_model(MODEL, category=category),
    )
    existing = _existing_doc_topic(condition_dir, split=split, category=category)
    if existing is not None:
        if existing.shape != result.expected_counts.shape:
            raise ValueError(
                f"the {split} doc-topic artifact of {condition_dir} has shape "
                f"{existing.shape} but the fold-in gives {result.expected_counts.shape}"
            )
        if not np.allclose(existing.sum(axis=1), result.expected_counts.sum(axis=1)):
            raise ValueError(
                f"the fold-in expected counts of {condition_dir} ({split}) do not sum "
                "to the sentence totals of the run's own doc-topic counts"
            )
    return result


def compute_sentlda_foldin_for_run(
    condition_dir: Path,
    *,
    split: str,
    dataset: str,
    data_run: str,
    category: str,
    foldin_config: CollapsedFoldInConfig | None = None,
    corpus: SentenceCorpus | None = None,
    extra_metadata: Mapping[str, Any] | None = None,
) -> FoldInRunResult:
    """Fold-in θ of one SentenceLDA run on one split from the artifacts on disk."""

    condition_dir = Path(condition_dir)
    started = time.perf_counter()
    if corpus is None:
        corpus = load_sentence_corpus(condition_dir, split=split)
    elif corpus.split != split or corpus.condition_dir != condition_dir:
        raise ValueError(
            f"corpus describes {corpus.condition_dir} ({corpus.split}), "
            f"not {condition_dir} ({split})"
        )
    return compute_sentlda_foldin(
        condition_dir,
        documents=corpus.documents,
        split=split,
        dataset=dataset,
        data_run=data_run,
        category=category,
        condition_fp=condition_fingerprint_of(condition_dir),
        corpus_sha1=corpus.sentence_sha1,
        foldin_config=foldin_config,
        extra_metadata={"written_by": "vmf-foldin-theta", **dict(extra_metadata or {})},
        timing={"load_corpus_sec": time.perf_counter() - started},
    )


__all__ = [
    "ASSIGNMENT_UNIT_TYPE",
    "MODEL",
    "SentenceCorpus",
    "compute_sentlda_foldin",
    "compute_sentlda_foldin_for_run",
    "load_sentence_corpus",
    "sentlda_foldin_fingerprint",
    "sentlda_vocabulary_fingerprint",
    "tokenized_sentence_fingerprint",
]
