"""Collapsed fold-in document-topic distributions of one gensim LDA run.

The LDA baseline (``bleilda``) saves gensim's variational document-topic
posterior, with the library's 0.01 cut-off, as its document-topic matrix
(``params/lda_comp.pkl``, ``infer/<category>.pkl``). This module re-estimates
both splits with the estimator that vMF Sentence LDA, SentenceLDA and MvTM share
(:mod:`.theta`): the frozen topic-word distributions ``phi[k, w]`` of
``params/model.gensim`` give a ``(V, K)`` table of token log likelihoods, and the
collapsed fold-in runs over each document's in-vocabulary word tokens
(out-of-vocabulary tokens are dropped, as ``Dictionary.doc2bow`` drops them at
inference), ``chunk_docs`` documents per sampler call. The likelihoods and the
Dirichlet parameter are the ones the representative-word extraction of the same
run uses (:func:`src.evaluation.word_based.topic_word_runtime._load_bleilda`).

The artifacts follow the baseline layout: ``params/<category>_doc_topic_foldin.pkl``
and ``..._foldin_counts.pkl`` for the training split, the same names under
``infer/`` for the held-out split, and ``foldin_meta.json`` in the run directory.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from src.core.artifacts import load_artifact_pickle
from src.evaluation.foldin.artifacts import (
    DEFAULT_CHUNK_DOCS,
    FoldInLayout,
    FoldInRunResult,
    compute_foldin_from_type_table,
    condition_fingerprint_of,
    foldin_fingerprint,
    token_corpus_fingerprint,
)
from src.evaluation.foldin.mvtm import token_type_table
from src.evaluation.word_based.topic_assignment import CollapsedFoldInConfig
from src.evaluation.word_based.topic_word_model_adapters import (
    lda_log_likelihood_by_type,
)
from src.evaluation.word_based.topic_word_runtime import (
    _alpha_vector,
    _load_documents_and_ids,
)

MODEL = "bleilda"
ASSIGNMENT_UNIT_TYPE = "token"
PARAMS_DIRNAME = "params"
INFER_DIRNAME = "infer"
MODEL_FILENAME = "model.gensim"
TRAIN_DOC_TOPIC_FILENAME = "lda_comp.pkl"
#: The document-topic estimators of a gensim LDA run that readers of its
#: artifacts can offer: this module's fold-in (default since 2026-11-08) or
#: gensim's variational posterior.
LDA_ESTIMATORS: tuple[str, ...] = ("foldin", "variational")
DEFAULT_LDA_ESTIMATOR = "foldin"


def validate_lda_estimator(value: str) -> str:
    key = str(value).strip().lower().replace("-", "_")
    if key not in LDA_ESTIMATORS:
        raise ValueError(
            f"Unsupported LDA theta estimator {value!r}; "
            f"use one of {', '.join(LDA_ESTIMATORS)}"
        )
    return key


@dataclass(frozen=True)
class LdaTokenCorpus:
    """The preprocessed documents of one split of a gensim LDA run."""

    condition_dir: Path
    split: str
    documents: list[Any]
    raw_doc_indices: list[int]
    token_sha1: str

    @property
    def num_documents(self) -> int:
        return len(self.documents)


@dataclass(frozen=True)
class LdaFrozenParameters:
    """``phi`` as a ``(V, K)`` log table over the model vocabulary, and ``alpha``."""

    vocabulary: list[str]
    log_likelihood_by_word: np.ndarray  # (V, K)
    alpha: np.ndarray  # (K,)

    @property
    def num_topics(self) -> int:
        return int(self.alpha.size)

    @property
    def word_index(self) -> dict[str, int]:
        return {word: index for index, word in enumerate(self.vocabulary)}


def load_lda_token_corpus(condition_dir: Path, *, split: str) -> LdaTokenCorpus:
    """``params/`` (train) or ``infer/`` (test) ``preprocessed_corpus.pkl`` with its selection."""

    condition_dir = Path(condition_dir)
    documents, raw_ids = _load_documents_and_ids(
        model=MODEL, condition_dir=condition_dir, split=split
    )
    return LdaTokenCorpus(
        condition_dir=condition_dir,
        split=split,
        documents=list(documents),
        raw_doc_indices=[int(value) for value in raw_ids],
        token_sha1=token_corpus_fingerprint(documents),
    )


def load_lda_model(condition_dir: Path):
    """The run's ``params/model.gensim``."""

    from gensim.models.ldamodel import LdaModel

    path = Path(condition_dir) / PARAMS_DIRNAME / MODEL_FILENAME
    if not path.exists():
        raise FileNotFoundError(f"gensim LDA model not found: {path}")
    return LdaModel.load(path.as_posix())


def lda_frozen_parameters(lda) -> LdaFrozenParameters:
    """The frozen topic-word log table and Dirichlet parameter of a fitted gensim LDA."""

    phi = np.asarray(lda.get_topics(), dtype=np.float64)
    vocabulary = [str(lda.id2word[index]) for index in range(phi.shape[1])]
    return LdaFrozenParameters(
        vocabulary=vocabulary,
        log_likelihood_by_word=lda_log_likelihood_by_type(phi),
        alpha=_alpha_vector(lda.alpha, int(phi.shape[0])),
    )


def lda_vocabulary_fingerprint(vocabulary: Sequence[str]) -> str:
    """The LDA counterpart of the encoder fingerprint: sha1 of the sorted model
    vocabulary, as SentenceLDA names its vocabulary."""

    digest = hashlib.sha1()
    for word in sorted(str(item) for item in vocabulary):
        digest.update(word.encode("utf-8"))
        digest.update(b"\x1f")
    return digest.hexdigest()[:16]


def lda_token_log_likelihoods(
    documents: Sequence[Any], parameters: LdaFrozenParameters
) -> tuple[np.ndarray, list[np.ndarray], list[str]]:
    """``(table (V_cov, K), type_ids_by_doc, covered_words)`` under the frozen topics."""

    word_index = parameters.word_index
    covered_words, type_ids_by_doc = token_type_table(documents, supported=word_index)
    rows = np.asarray([word_index[word] for word in covered_words], dtype=np.int64)
    table = (
        parameters.log_likelihood_by_word[rows]
        if rows.size
        else np.zeros((0, parameters.num_topics), dtype=np.float64)
    )
    return table, type_ids_by_doc, covered_words


def compute_lda_foldin(
    *,
    documents: Sequence[Any],
    parameters: LdaFrozenParameters,
    split: str,
    dataset: str,
    data_run: str,
    category: str,
    condition_fp: str,
    corpus_sha1: str | None = None,
    foldin_config: CollapsedFoldInConfig | None = None,
    chunk_docs: int = DEFAULT_CHUNK_DOCS,
    extra_metadata: Mapping[str, Any] | None = None,
    timing: Mapping[str, float] | None = None,
) -> FoldInRunResult:
    """The fold-in of one split (``train``, ``test`` or ``external``) from in-memory
    parameters, shared by the post-hoc command and the external-corpus estimator."""

    timings: dict[str, float] = dict(timing or {})
    started = time.perf_counter()
    table, type_ids_by_doc, covered_words = lda_token_log_likelihoods(
        documents, parameters
    )
    timings["log_likelihood_sec"] = time.perf_counter() - started
    return compute_foldin_from_type_table(
        log_likelihood_by_type=table,
        type_ids_by_doc=type_ids_by_doc,
        alpha=parameters.alpha,
        split=split,
        config=foldin_config,
        encoder_fp=lda_vocabulary_fingerprint(parameters.vocabulary),
        corpus_sha1=(
            corpus_sha1
            if corpus_sha1 is not None
            else token_corpus_fingerprint(documents)
        ),
        condition_fp=condition_fp,
        dataset=dataset,
        data_run=data_run,
        category=category,
        encoder_model_name=None,
        extra_metadata={
            "num_covered_word_types": len(covered_words),
            "topic_word_source": f"{PARAMS_DIRNAME}/{MODEL_FILENAME} get_topics()",
            **dict(extra_metadata or {}),
        },
        timing=timings,
        model=MODEL,
        assignment_unit_type=ASSIGNMENT_UNIT_TYPE,
        chunk_docs=chunk_docs,
        layout=FoldInLayout.for_model(MODEL, category=category),
    )


def lda_foldin_fingerprint(
    condition_dir: Path,
    *,
    split: str,
    config: CollapsedFoldInConfig,
    chunk_docs: int = DEFAULT_CHUNK_DOCS,
    corpus: LdaTokenCorpus | None = None,
    parameters: LdaFrozenParameters | None = None,
) -> str:
    """The fingerprint the split's artifacts must carry to be current."""

    corpus = corpus or load_lda_token_corpus(condition_dir, split=split)
    parameters = parameters or lda_frozen_parameters(load_lda_model(condition_dir))
    return foldin_fingerprint(
        config=config,
        encoder_fp=lda_vocabulary_fingerprint(parameters.vocabulary),
        corpus_sha1=corpus.token_sha1,
        condition_fp=condition_fingerprint_of(condition_dir),
        assignment_unit_type=ASSIGNMENT_UNIT_TYPE,
        chunk_docs=chunk_docs,
    )


def _existing_doc_topic_rows(
    condition_dir: Path, *, split: str, category: str
) -> int | None:
    path = (
        Path(condition_dir) / PARAMS_DIRNAME / TRAIN_DOC_TOPIC_FILENAME
        if split == "train"
        else Path(condition_dir) / INFER_DIRNAME / f"{category}.pkl"
    )
    if not path.exists():
        return None
    values = np.asarray(load_artifact_pickle(path))
    return int(values.shape[0]) if values.ndim == 2 else None


def compute_lda_foldin_for_run(
    condition_dir: Path,
    *,
    split: str,
    dataset: str,
    data_run: str,
    category: str,
    foldin_config: CollapsedFoldInConfig | None = None,
    chunk_docs: int = DEFAULT_CHUNK_DOCS,
    corpus: LdaTokenCorpus | None = None,
    parameters: LdaFrozenParameters | None = None,
) -> FoldInRunResult:
    """Fold-in θ of one gensim LDA run on one split from the artifacts on disk.

    Checks that the result has one row per document of the run's own
    document-topic matrix and that each document's expected counts sum to its
    in-vocabulary tokens.
    """

    condition_dir = Path(condition_dir)
    timing: dict[str, float] = {}
    started = time.perf_counter()
    if corpus is None:
        corpus = load_lda_token_corpus(condition_dir, split=split)
    elif corpus.split != split or corpus.condition_dir != condition_dir:
        raise ValueError(
            f"corpus describes {corpus.condition_dir} ({corpus.split}), "
            f"not {condition_dir} ({split})"
        )
    timing["load_corpus_sec"] = time.perf_counter() - started
    if parameters is None:
        parameters = lda_frozen_parameters(load_lda_model(condition_dir))
    result = compute_lda_foldin(
        documents=corpus.documents,
        parameters=parameters,
        split=split,
        dataset=dataset,
        data_run=data_run,
        category=category,
        condition_fp=condition_fingerprint_of(condition_dir),
        corpus_sha1=corpus.token_sha1,
        foldin_config=foldin_config,
        chunk_docs=chunk_docs,
        extra_metadata={"written_by": "vmf-foldin-theta"},
        timing=timing,
    )
    existing_rows = _existing_doc_topic_rows(
        condition_dir, split=split, category=category
    )
    if existing_rows is not None and existing_rows != result.theta.shape[0]:
        raise ValueError(
            f"the {split} doc-topic artifact of {condition_dir} has {existing_rows} rows "
            f"but the {split} corpus has {result.theta.shape[0]} documents"
        )
    sampled = np.rint(result.expected_counts.sum(axis=1)).astype(np.int64)
    if not np.array_equal(sampled, result.num_units):
        raise ValueError(
            f"fold-in counts of {condition_dir} ({split}) do not sum to the "
            "in-vocabulary token counts"
        )
    return result


__all__ = [
    "ASSIGNMENT_UNIT_TYPE",
    "DEFAULT_LDA_ESTIMATOR",
    "LDA_ESTIMATORS",
    "MODEL",
    "LdaFrozenParameters",
    "LdaTokenCorpus",
    "compute_lda_foldin",
    "compute_lda_foldin_for_run",
    "lda_foldin_fingerprint",
    "lda_frozen_parameters",
    "lda_token_log_likelihoods",
    "lda_vocabulary_fingerprint",
    "load_lda_model",
    "load_lda_token_corpus",
    "validate_lda_estimator",
]
