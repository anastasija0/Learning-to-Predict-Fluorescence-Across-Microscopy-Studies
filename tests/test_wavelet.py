"""Tests for D4-equivariant Haar wavelet features."""

import pytest
import torch

from src.preprocessing.wavelet import (
    centered_haar_energy,
    centered_haar_features,
    wavelet_features,
)


@pytest.fixture
def image():
    generator = torch.Generator().manual_seed(42)
    return torch.rand(1, 1, 257, 257, generator=generator)


def check_equivariance(fn, x):
    features = fn(x)

    # Check all eight transformations of D4.
    for flip in (False, True):
        for k in range(4):
            def transform(t):
                t = torch.rot90(t, k, (-2, -1))
                return t.flip(-1) if flip else t

            actual = fn(transform(x))
            expected = transform(features)
            error = (actual - expected).abs().max().item()
            assert error < 1e-6, f"Rotation={90*k}, flip={flip}, error={error}"


@pytest.mark.parametrize("level", [1, 2, 3, 4])
def test_haar_energy_equivariance(image, level):
    check_equivariance(lambda x: centered_haar_energy(x, level), image)


@pytest.mark.parametrize("fn, channels", [
    (lambda x: wavelet_features(x, (1,)), 2),
    (centered_haar_features, 4),
    (lambda x: wavelet_features(x, (1, 2)), 3),
    (lambda x: wavelet_features(x, (1, 2, 3, 4)), 5),
], ids=["N1", "N2", "N3", "N4"])
def test_wavelet_features(image, fn, channels):
    features = fn(image)
    assert features.shape == (1, channels, 257, 257)
    torch.testing.assert_close(features[:, :1], image, rtol=0, atol=0)
    check_equivariance(fn, image)