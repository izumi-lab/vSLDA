from __future__ import annotations

import json
import logging

import numpy as np
import pytest

from src.core.progress import NullProgressReporter
from src.models.vmf_sentence_lda import VMFLDATrainer
from src.utils.document_embedding_cache import (
    ENV_VAR,
    CachedSentenceEncoder,
    cache_root_from_env,
    document_key,
    load_or_build_document_cache,
)


class CountingEncoder:
    """Deterministic pseudo-encoder; counts its encode calls."""

    dim = 4

    def __init__(self) -> None:
        self.calls = 0

    def encode(self, sentences, **kwargs):
        self.calls += 1
        rows = []
        for text in sentences:
            rng = np.random.default_rng(abs(hash(("v", text))) % (2**32))
            rows.append(rng.normal(size=self.dim))
        return np.asarray(rows, dtype=np.float32).reshape(len(sentences), self.dim)

    def get_sentence_embedding_dimension(self) -> int:
        return self.dim


CORPUS = [["a", "b", "c"], ["d", "e"], ["a", "b", "c"], ["f", "g", "h", "i"], []]
PAYLOAD = {"model_name": "fake", "encode_prefix": None}


def _build(tmp_path, encoder, corpus=CORPUS, payload=PAYLOAD):
    return load_or_build_document_cache(
        tmp_path,
        dataset_tag="ds",
        encoder_payload=payload,
        documents=corpus,
        encode=encoder.encode,
        device="cpu",
    )


def test_build_then_hit_returns_identical_arrays(tmp_path):
    encoder = CountingEncoder()
    first = _build(tmp_path, encoder)
    assert not first.cache_hit
    assert encoder.calls == 3  # duplicates and the empty document are not encoded
    second = _build(tmp_path, CountingEncoder())
    assert second.cache_hit
    for doc in CORPUS[:4]:
        assert np.array_equal(first.lookup(doc), encoder.encode(doc))
        assert np.array_equal(second.lookup(doc), first.lookup(doc))
        assert second.lookup(doc).dtype == np.float32
    assert second.lookup([]) is None
    manifest = json.loads((second.cache_dir / "manifest.json").read_text())
    assert manifest["num_documents"] == 3 and manifest["total_sentences"] == 9


def test_cache_dir_depends_on_encoder_payload_not_device(tmp_path):
    a = _build(tmp_path, CountingEncoder())
    b = _build(
        tmp_path, CountingEncoder(), payload={**PAYLOAD, "encode_prefix": "query: "}
    )
    assert a.cache_dir != b.cache_dir
    c = load_or_build_document_cache(
        tmp_path,
        dataset_tag="ds",
        encoder_payload=PAYLOAD,
        documents=CORPUS,
        encode=CountingEncoder().encode,
        device="cuda",
    )
    assert c.cache_dir == a.cache_dir and c.cache_hit


def test_document_key_separates_sentence_boundaries():
    assert document_key(["ab", "c"]) != document_key(["a", "bc"])
    assert document_key(["a"]) != document_key(["a", ""])


def test_proxy_serves_cached_documents_and_delegates_the_rest(tmp_path):
    encoder = CountingEncoder()
    cache = _build(tmp_path, encoder)
    proxy = CachedSentenceEncoder(encoder, cache)
    before = encoder.calls
    assert np.array_equal(proxy.encode(["d", "e"]), encoder.encode(["d", "e"]))
    assert encoder.calls == before + 1  # only the comparison call above
    proxy.encode(["unseen"])
    assert proxy.cache_hits == 1 and proxy.cache_misses == 1
    assert proxy.get_sentence_embedding_dimension() == 4


def test_cache_root_from_env(monkeypatch, tmp_path):
    monkeypatch.delenv(ENV_VAR, raising=False)
    assert cache_root_from_env() is None
    monkeypatch.setenv(ENV_VAR, str(tmp_path))
    assert cache_root_from_env() == tmp_path


@pytest.mark.parametrize("kappa_solver", ["newton", "banerjee"])
def test_trainer_with_cached_encoder_is_bit_identical(tmp_path, kappa_solver):
    corpus = [["a", "b", "c"], ["d", "e"], ["f", "g", "h", "i"], ["a", "e", "i"]]

    def fit(encoder):
        np.random.seed(0)
        model = VMFLDATrainer(
            corpus=corpus,
            encoder=encoder,
            num_topics=3,
            alpha=1.0,
            kappa=1.0,
            num_components=1,
            pre_normalize_transform="none",
            kappa_solver=kappa_solver,
            log=logging.getLogger("test-doc-cache"),
            progress=NullProgressReporter(),
        )
        model.sample(
            num_iterations=6, num_sweeps=2, num_samples=1, estimate_alpha=False
        )
        return model

    plain = fit(CountingEncoder())
    raw = CountingEncoder()
    cache = _build(tmp_path, raw, corpus=corpus)
    proxied = CachedSentenceEncoder(CountingEncoder(), cache)
    cached = fit(proxied)
    assert proxied.cache_misses == 0
    assert [z.tolist() for z in cached.topic_assignments] == [
        z.tolist() for z in plain.topic_assignments
    ]
    assert np.array_equal(cached.kappa_per_topic, plain.kappa_per_topic)


def test_require_hit_raises_on_miss(tmp_path, monkeypatch):
    from src.utils.document_embedding_cache import REQUIRE_HIT_ENV_VAR

    monkeypatch.setenv(REQUIRE_HIT_ENV_VAR, "1")
    encoder = CountingEncoder()
    with pytest.raises(FileNotFoundError, match="required but missing"):
        _build(tmp_path, encoder)
    assert encoder.calls == 0
    monkeypatch.delenv(REQUIRE_HIT_ENV_VAR)
    _build(tmp_path, encoder)
    monkeypatch.setenv(REQUIRE_HIT_ENV_VAR, "1")
    assert _build(tmp_path, CountingEncoder()).cache_hit


def test_complete_marker_without_arrays_is_not_a_hit(tmp_path):
    first = _build(tmp_path, CountingEncoder())
    (first.cache_dir / "embeddings.npy").unlink()
    encoder = CountingEncoder()
    rebuilt = _build(tmp_path, encoder)
    assert not rebuilt.cache_hit and encoder.calls == 3
