"""Opt-in on-disk cache of the per-document encoder output used by vSLDA training.

Training encodes every document with one ``encoder.encode(doc)`` call
(:class:`src.models.vmf_encoding.VMFDocumentEncoder`). This cache stores exactly
those outputs, keyed by the document's sentences, so a run on another machine
(or a GPU-less host) reads the same arrays instead of encoding again. Reading
from the cache gives the trainer bit-identical inputs to the run that wrote it;
the condition fingerprint and the run artifacts do not depend on it.

Enabled only when ``SST_EMBEDDING_CACHE_ROOT`` is set (``experiments run
--embedding-cache-root`` sets it); unset, nothing here runs.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

ENV_VAR = "SST_EMBEDDING_CACHE_ROOT"
#: When set to 1, a cache miss is an error instead of an encoding run (for hosts
#: that must only read caches written elsewhere, e.g. GPU-less machines).
REQUIRE_HIT_ENV_VAR = "SST_EMBEDDING_CACHE_REQUIRE_HIT"
SCHEMA = "vmf_document_embedding_cache"
SCHEMA_VERSION = 1
_SENTENCE_SEPARATOR = "\x1e"


def cache_root_from_env() -> Path | None:
    """The cache root named by ``SST_EMBEDDING_CACHE_ROOT``, or None when unset."""

    value = os.environ.get(ENV_VAR, "").strip()
    return Path(value) if value else None


def document_key(document: Sequence[str]) -> str:
    """Stable key of one document: sha1 of its sentence count and sentences."""

    payload = f"{len(document)}{_SENTENCE_SEPARATOR}" + _SENTENCE_SEPARATOR.join(
        str(sentence) for sentence in document
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def encoder_cache_fingerprint(encoder_payload: Mapping[str, Any]) -> str:
    """Short hash of the encoder settings that change the encoder output.

    The device is deliberately not part of it: a cache written on a GPU is meant
    to be read on CPU hosts (the manifest records the writing device).
    """

    text = json.dumps(
        dict(encoder_payload), sort_keys=True, ensure_ascii=False, default=str
    )
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


@dataclass
class DocumentEmbeddingCache:
    """Encoder outputs of the cached documents, looked up by :func:`document_key`."""

    cache_dir: Path
    cache_hit: bool
    manifest: dict[str, Any]
    _arrays: dict[str, np.ndarray] = field(default_factory=dict, repr=False)

    def lookup(self, document: Sequence[str]) -> np.ndarray | None:
        return self._arrays.get(document_key(document))

    def __len__(self) -> int:
        return len(self._arrays)

    def report(self) -> dict[str, Any]:
        return {
            "cache_dir": str(self.cache_dir),
            "cache_hit": bool(self.cache_hit),
            "encoder_fingerprint": self.manifest.get("encoder_fingerprint"),
            "corpus_sha1": self.manifest.get("corpus_sha1"),
            "num_documents": self.manifest.get("num_documents"),
            "total_sentences": self.manifest.get("total_sentences"),
            "written_on_device": self.manifest.get("device"),
        }


def _unique_documents(
    documents: Sequence[Sequence[str]],
) -> tuple[list[str], list[Sequence[str]]]:
    keys: list[str] = []
    docs: list[Sequence[str]] = []
    seen: set[str] = set()
    for document in documents:
        if len(document) == 0:
            continue  # the trainer handles empty documents without the encoder output
        key = document_key(document)
        if key in seen:
            continue
        seen.add(key)
        keys.append(key)
        docs.append(document)
    return keys, docs


def _corpus_sha1(keys: Sequence[str]) -> str:
    return hashlib.sha1("\n".join(keys).encode("ascii")).hexdigest()


def _load(cache_dir: Path, keys: Sequence[str]) -> DocumentEmbeddingCache | None:
    if not (cache_dir / "COMPLETE.json").exists():
        return None
    # a copy interrupted mid-transfer can carry COMPLETE.json without the arrays
    # (rsync sends files in name order): treat it as absent, never as a hit
    required = ("manifest.json", "keys.json", "embeddings.npy", "doc_offsets.npy")
    if not all((cache_dir / name).exists() for name in required):
        return None
    manifest = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
    stored_keys = json.loads((cache_dir / "keys.json").read_text(encoding="utf-8"))
    if list(stored_keys) != list(keys):
        raise ValueError(
            f"document keys of the cache differ from the corpus: {cache_dir}"
        )
    embeddings = np.load(
        cache_dir / "embeddings.npy", allow_pickle=False, mmap_mode="r"
    )
    offsets = np.load(cache_dir / "doc_offsets.npy", allow_pickle=False)
    if offsets.shape[0] != len(keys) + 1 or int(offsets[-1]) != embeddings.shape[0]:
        raise ValueError(f"corrupt document offsets in {cache_dir}")
    arrays = {
        key: embeddings[int(offsets[i]) : int(offsets[i + 1])]
        for i, key in enumerate(keys)
    }
    return DocumentEmbeddingCache(
        cache_dir=cache_dir, cache_hit=True, manifest=manifest, _arrays=arrays
    )


def load_or_build_document_cache(
    root: Path,
    *,
    dataset_tag: str,
    encoder_payload: Mapping[str, Any],
    documents: Sequence[Sequence[str]],
    encode: Callable[[list[str]], Any],
    device: str,
    log: Any | None = None,
) -> DocumentEmbeddingCache:
    """Read the cache of ``documents`` under ``root``, or encode them and write it.

    ``encode`` must be the call the trainer makes (``encoder.encode(doc)``), so
    the cached arrays equal what training would compute on the writing device.
    Concurrent writers are safe: each writes into a temporary directory and the
    first rename wins.
    """

    keys, unique_docs = _unique_documents(documents)
    encoder_fp = encoder_cache_fingerprint(encoder_payload)
    corpus_sha1 = _corpus_sha1(keys)
    cache_dir = Path(root) / str(dataset_tag) / encoder_fp / corpus_sha1[:16]

    cached = _load(cache_dir, keys)
    if cached is not None:
        if log is not None:
            log.info(
                "Document embedding cache hit: %s (%d documents)", cache_dir, len(keys)
            )
        return cached

    if os.environ.get(REQUIRE_HIT_ENV_VAR, "").strip() == "1":
        raise FileNotFoundError(
            f"document embedding cache required but missing: {cache_dir} "
            f"(encoder fingerprint {encoder_fp}, corpus {corpus_sha1[:16]})"
        )
    if log is not None:
        log.info(
            "Document embedding cache miss: encoding %d documents -> %s",
            len(keys),
            cache_dir,
        )
    blocks: list[np.ndarray] = []
    offsets = [0]
    for document in unique_docs:
        values = np.asarray(encode(list(document)))
        if values.ndim == 1:
            values = values.reshape(1, -1)
        if values.shape[0] != len(document):
            raise ValueError(
                f"encoder returned {values.shape[0]} rows for {len(document)} sentences"
            )
        blocks.append(values)
        offsets.append(offsets[-1] + values.shape[0])
    if blocks:
        embeddings = np.concatenate(blocks, axis=0)
    else:
        embeddings = np.zeros((0, 0), dtype=np.float32)
    manifest = {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "dataset_tag": str(dataset_tag),
        "encoder_payload": {k: encoder_payload[k] for k in sorted(encoder_payload)},
        "encoder_fingerprint": encoder_fp,
        "corpus_sha1": corpus_sha1,
        "num_documents": len(keys),
        "total_sentences": int(embeddings.shape[0]),
        "embedding_dim": int(embeddings.shape[1]) if embeddings.ndim == 2 else 0,
        "dtype": str(embeddings.dtype),
        "device": str(device),
        "created_at": datetime.now(UTC).isoformat(),
    }

    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix=f".{cache_dir.name}.", dir=cache_dir.parent))
    try:
        np.save(tmp_dir / "embeddings.npy", embeddings, allow_pickle=False)
        np.save(
            tmp_dir / "doc_offsets.npy",
            np.asarray(offsets, dtype=np.int64),
            allow_pickle=False,
        )
        (tmp_dir / "keys.json").write_text(json.dumps(keys), encoding="utf-8")
        (tmp_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        (tmp_dir / "COMPLETE.json").write_text(
            json.dumps({"schema": SCHEMA, "corpus_sha1": corpus_sha1}), encoding="utf-8"
        )
        if cache_dir.exists() and _load(cache_dir, keys) is None:
            # an incomplete copy (e.g. an interrupted transfer) is moved aside
            broken = cache_dir.with_name(f".{cache_dir.name}.broken.{os.getpid()}")
            os.rename(cache_dir, broken)
            shutil.rmtree(broken, ignore_errors=True)
        try:
            os.rename(tmp_dir, cache_dir)
        except OSError:
            pass  # another process finished first; its cache is read below
    finally:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)

    loaded = _load(cache_dir, keys)
    if loaded is None:
        raise RuntimeError(f"document embedding cache was not written: {cache_dir}")
    loaded.cache_hit = False
    return loaded


class CachedSentenceEncoder:
    """Delegates to a sentence encoder; ``encode(doc)`` of a cached document
    returns the stored array instead of running the model."""

    def __init__(self, encoder: Any, cache: DocumentEmbeddingCache) -> None:
        self._encoder = encoder
        self._cache = cache
        self.cache_hits = 0
        self.cache_misses = 0

    def encode(self, sentences: Sequence[str], **encode_kwargs: Any) -> Any:
        if not encode_kwargs:
            cached = self._cache.lookup(sentences)
            if cached is not None:
                self.cache_hits += 1
                return cached
        self.cache_misses += 1
        return self._encoder.encode(sentences, **encode_kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._encoder, name)


__all__ = [
    "ENV_VAR",
    "REQUIRE_HIT_ENV_VAR",
    "CachedSentenceEncoder",
    "DocumentEmbeddingCache",
    "cache_root_from_env",
    "document_key",
    "encoder_cache_fingerprint",
    "load_or_build_document_cache",
]
