"""Undecimated Haar wavelet features for microscopy images."""

import torch
import torch.nn.functional as F


def haar_swt(x, level=1):
    """Return dilated Haar coefficients (LL, LH, HL, HH) without downsampling."""
    filters = x.new_tensor([
        [[1, 1], [1, 1]],
        [[1, -1], [1, -1]],
        [[1, 1], [-1, -1]],
        [[1, -1], [-1, 1]],
    ]).unsqueeze(1) / 2

    d = 2 ** (level - 1)
    x = F.pad(x, (0, d, 0, d), mode="replicate")
    return F.conv2d(x, filters, dilation=d)


def wavelet_energy(coeffs):
    """Combine directional detail coefficients."""
    return coeffs[:, 1:].square().sum(dim=1, keepdim=True).sqrt()


def centered_haar_energy(x, level=1):
    """Haar detail energy averaged over four alignments to preserve D4 equivariance."""
    filters = x.new_tensor([
        [[1, -1], [1, -1]],
        [[1, 1], [-1, -1]],
        [[1, -1], [-1, 1]],
    ]).unsqueeze(1) / 2

    d = 2 ** (level - 1)
    energies = []

    for left in (0, d):
        for top in (0, d):
            padded = F.pad(
                x, (left, d - left, top, d - top),
                mode="replicate"
            )
            coeffs = F.conv2d(padded, filters, dilation=d)
            energy = coeffs.square().sum(dim=1, keepdim=True)
            energies.append(energy)

    return torch.stack(energies).mean(dim=0).sqrt()


def wavelet_features(x, levels=(1,)):
    """Append D4-symmetrized Haar energy maps to the input."""
    features = [x]
    for level in levels:
        features.append(centered_haar_energy(x, level))
    return torch.cat(features, dim=1)


def centered_haar_features(x, level=1):
    """Append D4-equivariant approximation, axial and diagonal energy maps."""
    filters = x.new_tensor([
        [[1, 1], [1, 1]],
        [[1, -1], [1, -1]],
        [[1, 1], [-1, -1]],
        [[1, -1], [-1, 1]],
    ]).unsqueeze(1) / 2

    d = 2 ** (level - 1)
    features = []

    for left in (0, d):
        for top in (0, d):
            padded = F.pad(
                x, (left, d - left, top, d - top),
                mode="replicate"
            )
            c = F.conv2d(padded, filters, dilation=d)

            ll = c[:, :1] / 2
            axial = c[:, 1:3].square().sum(dim=1, keepdim=True)
            diagonal = c[:, 3:4].square()

            features.append(torch.cat([ll, axial, diagonal], dim=1))

    f = torch.stack(features).mean(dim=0)
    return torch.cat([x, f[:, :1], f[:, 1:].sqrt()], dim=1)


def extra_channels(cfg):
    """Number of additional input channels introduced by wavelet features."""
    if cfg.wavelet_mode == "energy":
        return len(cfg.wavelet_levels)
    if cfg.wavelet_mode == "details":
        return 3
    return 0


def augment_input(x, cfg):
    """Append the configured wavelet features to the input."""
    if cfg.wavelet_mode == "none":
        return x
    if cfg.wavelet_mode == "energy":
        return wavelet_features(x, cfg.wavelet_levels)
    return centered_haar_features(x, cfg.wavelet_levels[0])