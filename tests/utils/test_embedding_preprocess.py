from __future__ import annotations

import numpy as np
import pytest

from src.utils.embedding_preprocess import EmbeddingPreprocessor


def _anisotropic_sample(
    rng: np.random.Generator, *, n: int = 4000, d: int = 6
) -> np.ndarray:
    # Variance 9, 4, 1 along three orthonormal directions, 0.01 along the rest, plus a mean.
    basis, _ = np.linalg.qr(rng.normal(size=(d, d)))
    scales = np.array([3.0, 2.0, 1.0] + [0.1] * (d - 3))
    z = rng.normal(size=(n, d)) * scales
    return z @ basis.T + np.linspace(0.5, -0.5, d), basis, scales


def test_pca_fit_recovers_the_leading_eigenvectors_and_reduces_dimension() -> None:
    rng = np.random.default_rng(0)
    x, basis, _ = _anisotropic_sample(rng)
    pre = EmbeddingPreprocessor(mode="pca", pca_components=3)
    assert pre.output_dim == 3
    pre.fit_batches([x[:1000], x[1000:]], embedding_dim=x.shape[1])

    assert pre.projection_ is not None and pre.projection_.shape == (6, 3)
    # Orthonormal columns, and each spans the matching leading direction (sign-free).
    np.testing.assert_allclose(
        pre.projection_.T @ pre.projection_, np.eye(3), atol=1e-10
    )
    for j in range(3):
        assert abs(float(pre.projection_[:, j] @ basis[:, j])) > 0.99
    out = pre.transform(x[:5])
    assert out.shape == (5, 3)
    np.testing.assert_allclose(out, (x[:5] - pre.mean_) @ pre.projection_)
    assert pre.transform(x[0]).shape == (3,)
    # The projected training sample is centred and has decreasing variance per component.
    var = pre.transform(x).var(axis=0)
    assert var[0] > var[1] > var[2]
    assert pre.output_dim == 3


def test_pca_requires_components_and_rejects_more_than_the_dimension() -> None:
    x = np.random.default_rng(1).normal(size=(50, 4))
    with pytest.raises(ValueError, match="pca_components"):
        EmbeddingPreprocessor(mode="pca").fit_batches([x], embedding_dim=4)
    with pytest.raises(ValueError, match="exceeds"):
        EmbeddingPreprocessor(mode="pca", pca_components=5).fit_batches(
            [x], embedding_dim=4
        )
    with pytest.raises(ValueError, match="pca_components"):
        EmbeddingPreprocessor(mode="pca", pca_components=0)
    with pytest.raises(RuntimeError, match="projection"):
        unfitted = EmbeddingPreprocessor(mode="pca", pca_components=2)
        unfitted._fitted = True
        unfitted.transform(x)


def test_other_modes_keep_their_output_and_dimension() -> None:
    rng = np.random.default_rng(2)
    x, _, _ = _anisotropic_sample(rng, n=500)
    centred = EmbeddingPreprocessor(mode="mean_center")
    centred.fit_batches([x], embedding_dim=6)
    assert centred.output_dim is None and centred.projection_ is None
    np.testing.assert_allclose(centred.transform(x[:3]), x[:3] - x.mean(axis=0))

    whitened = EmbeddingPreprocessor(mode="whitening", whitening_eps=1e-5)
    whitened.fit_batches([x], embedding_dim=6)
    assert whitened.output_dim is None and whitened.projection_ is None
    cov = np.cov(whitened.transform(x), rowvar=False)
    np.testing.assert_allclose(cov, np.eye(6), atol=0.1)
    assert EmbeddingPreprocessor(mode="none").output_dim is None
