"""The pix2pix networks (Isola et al., 2017), as in junyanz/pytorch-CycleGAN-and-pix2pix (which ZeroCostDL4Mic runs).

  - generator: U-Net with `depth` stride-2 4x4 convolutions. For 256 px patches depth = 8 gives a 1x1
    bottleneck (their `unet_256`); in general depth = log2(patch_size), and patch_size must be divisible
    by 2**depth. Dropout 0.5 in the inner decoder blocks, tanh output.
  - discriminator: 70x70 PatchGAN (3 layers) on the input concatenated with the real or generated target.
"""
from __future__ import annotations

import torch
from torch import nn


def _norm(kind):
    if kind == "batch":
        return nn.BatchNorm2d
    if kind == "instance":
        return lambda c: nn.InstanceNorm2d(c, affine=False, track_running_stats=False)
    raise ValueError(kind)


class UNetGenerator(nn.Module):
    """cond_dim > 0: FiLM after every encoder level and decoder block from a metadata vector (conditioning.py),
    forward(x, cond) with cond (N, cond_dim); 0 = the plain U-Net (forward(x))."""

    def __init__(self, in_ch=1, out_ch=1, depth=8, ngf=64, norm="batch", dropout=True, cond_dim=0, cond_hidden=64):
        super().__init__()
        if depth < 5:
            raise ValueError("unet depth must be >= 5")
        norm_layer, bias = _norm(norm), norm != "batch"    # BatchNorm has its own bias
        chs = [ngf, ngf * 2, ngf * 4] + [ngf * 8] * (depth - 3)
        self.depth = depth

        self.down = nn.ModuleList()
        for i in range(depth):
            layers = [] if i == 0 else [nn.LeakyReLU(0.2)]
            layers.append(nn.Conv2d(in_ch if i == 0 else chs[i - 1], chs[i], 4, 2, 1, bias=bias))
            if 0 < i < depth - 1:                          # no norm on the first and the innermost layer
                layers.append(norm_layer(chs[i]))
            self.down.append(nn.Sequential(*layers))

        self.up = nn.ModuleList()                          # from the innermost level outwards
        for i in range(depth - 1, 0, -1):
            cin = chs[i] if i == depth - 1 else 2 * chs[i]    # 2x: concatenated skip connection
            layers = [nn.ReLU(), nn.ConvTranspose2d(cin, chs[i - 1], 4, 2, 1, bias=bias), norm_layer(chs[i - 1])]
            if dropout and 4 <= i <= depth - 2:            # the (depth - 5) middle ngf*8 blocks, as in the paper
                layers.append(nn.Dropout(0.5))
            self.up.append(nn.Sequential(*layers))
        self.final = nn.Sequential(nn.ReLU(), nn.ConvTranspose2d(2 * chs[0], out_ch, 4, 2, 1), nn.Tanh())
        self.film = None
        if cond_dim:                                       # after it all: the networks without it are unchanged
            from model.conditioning import MetaFiLM
            self.film = MetaFiLM(cond_dim, chs + [chs[i - 1] for i in range(depth - 1, 0, -1)], cond_hidden)

    def forward(self, x, cond=None):
        film = self.film(cond) if self.film is not None else None
        skips = []
        for level, layer in enumerate(self.down):
            x = layer(x)
            if film is not None:
                x = self.film.apply(x, level, film)
            skips.append(x)
        x = skips.pop()
        for k, layer in enumerate(self.up):
            h = layer(x)
            if film is not None:
                h = self.film.apply(h, self.depth + k, film)
            x = torch.cat([h, skips.pop()], 1)
        return self.final(x)


class PatchDiscriminator(nn.Module):
    """Classifies overlapping patches as real or fake; with 3 layers each output sees a 70x70 window."""

    def __init__(self, in_ch=2, ndf=64, n_layers=3, norm="batch"):
        super().__init__()
        norm_layer, bias = _norm(norm), norm != "batch"
        layers = [nn.Conv2d(in_ch, ndf, 4, 2, 1), nn.LeakyReLU(0.2, True)]
        mult = 1
        for n in range(1, n_layers + 1):
            prev, mult = mult, min(2 ** n, 8)
            layers += [nn.Conv2d(ndf * prev, ndf * mult, 4, 2 if n < n_layers else 1, 1, bias=bias),
                       norm_layer(ndf * mult), nn.LeakyReLU(0.2, True)]
        layers.append(nn.Conv2d(ndf * mult, 1, 4, 1, 1))  # logits, one per patch
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


def init_weights(net, gain=0.02):
    """N(0, 0.02) for conv weights, N(1, 0.02) for BatchNorm scales, as in the paper."""
    for m in net.modules():
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
            nn.init.normal_(m.weight, 0.0, gain)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.normal_(m.weight, 1.0, gain)
            nn.init.zeros_(m.bias)


class GANLoss(nn.Module):
    def __init__(self, mode="vanilla"):
        super().__init__()
        self.loss = nn.BCEWithLogitsLoss() if mode == "vanilla" else nn.MSELoss()

    def forward(self, logits, real):
        return self.loss(logits, torch.full_like(logits, 1.0 if real else 0.0))
