from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping

_SLUG_RE = re.compile(r"[^a-z0-9]+")

MODEL_ALIASES: dict[str, str] = {
    "sentence-transformers/all-minilm-l6-v2": "minilm",
    "all-minilm-l6-v2": "minilm",
    "sentence-transformers/all-mpnet-base-v2": "mpnet",
    "all-mpnet-base-v2": "mpnet",
    "baai/bge-base-en-v1.5": "bge",
    "bge-base-en-v1.5": "bge",
    "cl-nagoya/ruri-v3-130m": "ruri",
    "ruri-v3-130m": "ruri",
    "usif": "usif",
}

DEFAULT_MODEL_BY_EMBEDDING_VARIANT: dict[str, str] = {
    "minilm": "sentence-transformers/all-minilm-l6-v2",
    "mpnet": "sentence-transformers/all-mpnet-base-v2",
    "bge": "baai/bge-base-en-v1.5",
    "ruri": "cl-nagoya/ruri-v3-130m",
    "usif": "usif",
}

USIF_MODELS = {"usif"}
MODEL_DEFAULT_ENCODE_BATCH_SIZES: dict[str, int] = {
    "usif": 128,
}
MODEL_DEFAULT_KWARGS: dict[str, dict[str, Any]] = {
    "usif": {
        "word2vec": "glove-wiki-gigaword-100",
        "word_probability_source": "train",
        "component_policy": "auto",
    },
}

# Named encoder blocks selected with ``experiments run --encoder-preset <tag>``: one config per
# corpus, the encoder chosen on the command line instead of one YAML copy per encoder. Each
# preset replaces the identity fields of the config's encoder block (ENCODER_PRESET_FIELDS);
# device, pre_normalize_transform, strip_terminal_normalize and whitening_eps stay as configured.
# Values are written exactly as the per-encoder configs had them (case included), so the
# embedding-cache key and the run identity are unchanged. Opt-in only: nothing here changes how
# a config without --encoder-preset resolves.
# ``embedding_variant`` (optional) names the result path explicitly instead of the model alias;
# a preset that reduces the dimension of an encoder already in use needs it, otherwise its runs
# would share the latest/ pointer of the full-dimension runs. Hyphens only (``_`` separates the
# fields of a display key).
ENCODER_PRESET_FIELDS: tuple[str, ...] = (
    "model_name",
    "encode_prefix",
    "encode_prompt",
    "encode_prompt_name",
    "model_kwargs",
    "truncate_dim",
    "embedding_variant",
)
_EMBEDDING_VARIANT_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]*$")
_QWEN3_INSTRUCTION = (
    "Instruct: Identify the topic or theme of the given sentence\nQuery: "
)
ENCODER_PRESETS: dict[str, dict[str, Any]] = {
    # Japanese
    "ruri30": {"model_name": "cl-nagoya/ruri-v3-30m", "encode_prefix": "トピック: "},
    "ruri70": {"model_name": "cl-nagoya/ruri-v3-70m", "encode_prefix": "トピック: "},
    "ruri130": {"model_name": "cl-nagoya/ruri-v3-130m", "encode_prefix": "トピック: "},
    "ruri310": {"model_name": "cl-nagoya/ruri-v3-310m", "encode_prefix": "トピック: "},
    "me5s": {
        "model_name": "intfloat/multilingual-e5-small",
        "encode_prefix": "query: ",
    },
    # Multilingual
    "me5l": {
        "model_name": "intfloat/multilingual-e5-large",
        "encode_prefix": "query: ",
    },
    "bgem3": {"model_name": "BAAI/bge-m3"},
    # Decoder-based (last-token pooling, left padding from the model's sentence-transformers
    # config); the same clustering instruction on every sentence (MTEB convention), bf16.
    "qwen3": {
        "model_name": "Qwen/Qwen3-Embedding-0.6B",
        "encode_prefix": _QWEN3_INSTRUCTION,
        "model_kwargs": {"torch_dtype": "bfloat16"},
    },
    # Larger Qwen3 embeddings cut to 1024 dimensions (Matryoshka), comparable with 0.6B.
    "qwen3_4b": {
        "model_name": "Qwen/Qwen3-Embedding-4B",
        "encode_prefix": _QWEN3_INSTRUCTION,
        "model_kwargs": {"torch_dtype": "bfloat16"},
        "truncate_dim": 1024,
    },
    "qwen3_8b": {
        "model_name": "Qwen/Qwen3-Embedding-8B",
        "encode_prefix": _QWEN3_INSTRUCTION,
        "model_kwargs": {"torch_dtype": "bfloat16"},
        "truncate_dim": 1024,
    },
    # Qwen3-0.6B cut to its Matryoshka prefixes (dimension-reduction ablation, 2026-10-30).
    # Each is its own embedding cache and its own result path (``-d<N>``); the 1024-dim runs of
    # ``qwen3`` keep their names.
    **{
        f"qwen3_d{dim}": {
            "model_name": "Qwen/Qwen3-Embedding-0.6B",
            "encode_prefix": _QWEN3_INSTRUCTION,
            "model_kwargs": {"torch_dtype": "bfloat16"},
            "truncate_dim": dim,
            "embedding_variant": f"qwen3-embedding-0-6b-d{dim}",
        }
        for dim in (64, 128, 256, 512)
    },
    # Decoder-based Japanese model (last-token pooling, 1792 dimensions, no Matryoshka training;
    # non-commercial licence). Clustering instruction of the model card, verbatim.
    "sarashina2": {
        "model_name": "sbintuitions/sarashina-embedding-v2-1b",
        "encode_prefix": (
            "task: 与えられたドキュメントのトピックまたはテーマを特定してください。\nquery: "
        ),
        "model_kwargs": {"torch_dtype": "bfloat16"},
    },
    # English
    "bgebase": {"model_name": "BAAI/bge-base-en-v1.5"},
    "bgelarge": {"model_name": "BAAI/bge-large-en-v1.5"},
    "minilm": {"model_name": "sentence-transformers/all-minilm-l6-v2"},
    "gtebase": {"model_name": "thenlper/gte-base"},
    "e5large2": {"model_name": "intfloat/e5-large-v2", "encode_prefix": "query: "},
}


def encoder_preset(tag: str) -> dict[str, Any]:
    """A copy of the named encoder block (ENCODER_PRESETS); unknown tags raise."""

    key = str(tag).strip().lower()
    if key not in ENCODER_PRESETS:
        raise ValueError(
            f"Unknown encoder preset '{tag}'. "
            f"Available: {', '.join(sorted(ENCODER_PRESETS))}."
        )
    preset = ENCODER_PRESETS[key]
    return {
        field: dict(value) if isinstance(value, dict) else value
        for field, value in preset.items()
    }


@dataclass(frozen=True)
class ResolvedEncoderSettings:
    model_name: str
    backend: str
    pooling: str | None
    encode_prefix: str | None
    encode_prompt: str | None
    encode_prompt_name: str | None
    encode_batch_size: int | None
    model_kwargs: dict[str, Any]
    tokenizer_kwargs: dict[str, Any]
    normalize_embeddings: bool | None
    truncate_dim: int | None
    embedding_variant: str

    def payload(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "backend": self.backend,
            "pooling": self.pooling,
            "encode_prefix": self.encode_prefix,
            "encode_prompt": self.encode_prompt,
            "encode_prompt_name": self.encode_prompt_name,
            "encode_batch_size": self.encode_batch_size,
            "model_kwargs": dict(self.model_kwargs),
            "tokenizer_kwargs": dict(self.tokenizer_kwargs),
            "normalize_embeddings": self.normalize_embeddings,
            "truncate_dim": self.truncate_dim,
            "embedding_variant": self.embedding_variant,
        }


def _model_key(model_name: str) -> str:
    return str(model_name).strip().lower()


def _slugify(value: str) -> str:
    slug = _SLUG_RE.sub("-", value.strip().lower()).strip("-")
    return slug or "encoder"


def encoder_model_alias(model_name: str) -> str:
    key = _model_key(model_name)
    if key in MODEL_ALIASES:
        return MODEL_ALIASES[key]
    tail = str(model_name).rstrip("/").split("/")[-1]
    return _slugify(tail)


def embedding_variant_base(embedding_variant: str) -> str:
    variant = str(embedding_variant).strip().lower()
    for suffix in ("_raw", "_norm"):
        if variant.endswith(suffix):
            return variant[: -len(suffix)]
    return variant


def default_encoder_model_for_embedding_variant(
    embedding_variant: str,
) -> str | None:
    return DEFAULT_MODEL_BY_EMBEDDING_VARIANT.get(
        embedding_variant_base(embedding_variant)
    )


def normalize_encoder_backend(model_name: str, backend: str | None) -> str:
    normalized = str(backend or "auto").strip().lower().replace("-", "_")
    key = _model_key(model_name)
    if normalized == "auto":
        if key in USIF_MODELS:
            return "usif"
        return "sentence_transformers"
    if normalized in {"sentence_transformer", "sentence_transformers", "st"}:
        return "sentence_transformers"
    if normalized in {"simcse", "transformers_pooler"}:
        return "simcse"
    if normalized in {"usif", "u_sif"}:
        return "usif"
    raise ValueError(
        "encoder.backend must be one of auto, sentence_transformers, simcse, or usif."
    )


def resolve_encoder_settings(
    *,
    model_name: str,
    backend: str | None = "auto",
    pooling: str | None = None,
    encode_prefix: str | None = None,
    encode_prompt: str | None = None,
    encode_prompt_name: str | None = None,
    encode_batch_size: int | None = None,
    model_kwargs: Mapping[str, Any] | None = None,
    tokenizer_kwargs: Mapping[str, Any] | None = None,
    normalize_embeddings: bool | None = None,
    truncate_dim: int | None = None,
    embedding_variant: str | None = None,
) -> ResolvedEncoderSettings:
    resolved_backend = normalize_encoder_backend(model_name, backend)
    resolved_pooling = None if pooling is None else str(pooling).strip().lower()
    resolved_prefix = None if encode_prefix in {None, ""} else str(encode_prefix)
    resolved_prompt = None if encode_prompt in {None, ""} else str(encode_prompt)
    resolved_prompt_name = (
        None if encode_prompt_name in {None, ""} else str(encode_prompt_name)
    )
    if resolved_prefix is not None and resolved_prompt is not None:
        raise ValueError(
            "encoder.encode_prefix and encoder.encode_prompt are mutually exclusive."
        )
    if resolved_prompt is not None and resolved_prompt_name is not None:
        raise ValueError(
            "encoder.encode_prompt and encoder.encode_prompt_name are mutually exclusive."
        )

    key = _model_key(model_name)
    resolved_model_kwargs = {} if model_kwargs is None else dict(model_kwargs)
    if key in MODEL_DEFAULT_KWARGS:
        resolved_model_kwargs = {
            **MODEL_DEFAULT_KWARGS[key],
            **resolved_model_kwargs,
        }
    if resolved_backend == "simcse":
        if resolved_pooling == "cls_before_pooler":
            resolved_pooling = "cls"
        if resolved_pooling is None:
            resolved_pooling = "pooler"
        if resolved_pooling not in {"cls", "pooler"}:
            raise ValueError("simcse pooling must be 'cls' or 'pooler'.")

    resolved_encode_batch_size = (
        None if encode_batch_size is None else int(encode_batch_size)
    )
    if resolved_encode_batch_size is None:
        resolved_encode_batch_size = MODEL_DEFAULT_ENCODE_BATCH_SIZES.get(key)
    if resolved_encode_batch_size is None and resolved_backend == "simcse":
        resolved_encode_batch_size = 128
    if resolved_encode_batch_size is not None and resolved_encode_batch_size <= 0:
        raise ValueError("encoder.encode_batch_size must be > 0.")

    resolved_truncate_dim = None if truncate_dim is None else int(truncate_dim)
    if resolved_truncate_dim is not None and resolved_truncate_dim <= 0:
        raise ValueError("encoder.truncate_dim must be > 0.")

    if embedding_variant is None or not str(embedding_variant).strip():
        resolved_variant = encoder_model_alias(model_name)
    else:
        resolved_variant = str(embedding_variant).strip().lower()
        if not _EMBEDDING_VARIANT_PATTERN.match(resolved_variant):
            raise ValueError(
                "encoder.embedding_variant must consist of [a-z0-9-] only (no '_': it "
                f"separates the fields of a result path), got {embedding_variant!r}."
            )

    return ResolvedEncoderSettings(
        model_name=str(model_name),
        backend=resolved_backend,
        pooling=resolved_pooling,
        encode_prefix=resolved_prefix,
        encode_prompt=resolved_prompt,
        encode_prompt_name=resolved_prompt_name,
        encode_batch_size=resolved_encode_batch_size,
        model_kwargs=resolved_model_kwargs,
        tokenizer_kwargs={} if tokenizer_kwargs is None else dict(tokenizer_kwargs),
        normalize_embeddings=normalize_embeddings,
        truncate_dim=resolved_truncate_dim,
        embedding_variant=resolved_variant,
    )


def encoder_config_payload(
    *,
    model_name: str,
    backend: str | None = "auto",
    pooling: str | None = None,
    encode_prefix: str | None = None,
    encode_prompt: str | None = None,
    encode_prompt_name: str | None = None,
    encode_batch_size: int | None = None,
    model_kwargs: Mapping[str, Any] | None = None,
    tokenizer_kwargs: Mapping[str, Any] | None = None,
    normalize_embeddings: bool | None = None,
    truncate_dim: int | None = None,
    embedding_variant: str | None = None,
) -> dict[str, Any]:
    return resolve_encoder_settings(
        model_name=model_name,
        backend=backend,
        pooling=pooling,
        encode_prefix=encode_prefix,
        encode_prompt=encode_prompt,
        encode_prompt_name=encode_prompt_name,
        encode_batch_size=encode_batch_size,
        model_kwargs=model_kwargs,
        tokenizer_kwargs=tokenizer_kwargs,
        normalize_embeddings=normalize_embeddings,
        truncate_dim=truncate_dim,
        embedding_variant=embedding_variant,
    ).payload()
