"""Roto-translation equivariant pix2pix networks (escnn), chosen with model.equivariant (off: the baseline).

The generator is equivariant, G(g.x) = g.G(x), and the discriminator invariant, for every g of the group
(model.group): D4 = 90° rotations and reflections (default), C4 = 90° rotations, C8 / D8 = 45° rotations (with
reflections), only approximately equivariant on a pixel grid. The input is 1 trivial field (the grey-level
transmitted-light image), the output one trivial field per organelle, so the outputs transform as images.

Both networks mirror the baseline (networks.py) layer by layer, each op replaced by its equivariant counterpart:

    baseline                          equivariant
    4x4 conv, stride 2                R2Conv, odd kernel (eq_kernel, 3), stride 2, on regular fields
    transposed 4x4 conv, stride 2     R2Upsampling (bilinear, to the exact size of the skip) + R2Conv
    BatchNorm                         InnerBatchNorm (one mean / variance per regular field)
    LeakyReLU / ReLU / tanh           the same, pointwise on regular / trivial fields
    Dropout(0.5)                      FieldDropout(0.5) (whole fields)
    channel concatenation (skips)     tensor_directsum
    PatchGAN's last conv              GroupPooling, then a 1x1 conv to one logit per patch

Hidden layers have `fields` regular fields in the first level, x2 per level up to x8, as the baseline's ngf. With
model.eq_fields = 0 the number is chosen so the generator has the baseline's parameter count (within ±10%); the
same for the discriminator (eq_d_fields).

Exactness: a stride-2 convolution keeps 90° equivariance exact only if its sampling grid stays centred, i.e. its
input has an odd size. With `depth` stride-2 levels that holds for sizes 2^depth * m + 1 (valid_size): 257 for the
baseline's depth 8 (levels 257, 129, 65, 33, 17, 9, 5, 3 -> 2). Even sizes (256) give a small error, measured in
the tests. Whole images are predicted as tiles of the patch size (a valid size), or padded to the next valid size
and cropped back (validation/stitching.py, predict_padded).

escnn: pip install --no-deps escnn==1.0.11 && pip install lie-learn pymanopt autograd joblib. Its other dependency,
py3nj (Fortran), is only used for 3D groups; without --no-deps it needs a compiler (docker/Dockerfile).
"""
from __future__ import annotations

import functools
import math
import warnings

import torch
import torch.nn.functional as F
from torch import nn

GSPACES = {"D4": ("flipRot2dOnR2", 4), "C4": ("rot2dOnR2", 4), "C8": ("rot2dOnR2", 8), "D8": ("flipRot2dOnR2", 8)}


def escnn():
    """(gspaces, escnn.nn), or a clear error when escnn isn't installed."""
    try:
        with warnings.catch_warnings():                      # py3nj is only for 3D groups (see docker/Dockerfile)
            warnings.filterwarnings("ignore", message=".*py3nj")
            from escnn import gspaces, nn as enn
    except ImportError as e:
        raise SystemExit("model.equivariant needs escnn: pip install --no-deps escnn==1.0.11 && "
                         "pip install lie-learn pymanopt autograd joblib") from e
    return gspaces, enn


def gspace(group):
    gspaces, _ = escnn()
    fn, n = GSPACES[group]
    return getattr(gspaces, fn)(N=n)


def valid_size(n, depth):
    """True if every stride-2 level of an n-pixel input has an odd size (90° rotations stay exact)."""
    return n > 1 and (n - 1) % (2 ** depth) == 0


def next_valid_size(n, depth):
    """The smallest valid size >= n: 2^depth * m + 1."""
    step = 2 ** depth
    return step * max(1, math.ceil((n - 1) / step)) + 1


def depth_for(patch, unet_depth=0):
    """The U-Net depth: unet_depth if set, else the largest depth <= 8 that keeps `patch` valid, else log2."""
    if unet_depth:
        return unet_depth
    for d in range(8, 4, -1):
        if valid_size(patch, d):
            return d
    return max(5, int(round(math.log2(patch))))


def _mult(depth):
    return [1, 2, 4] + [8] * (depth - 3)


# ============================================================================ generator
class EquivariantUNet(nn.Module):
    """The baseline U-Net (networks.UNetGenerator) with equivariant layers. Takes and returns plain tensors:
    (N, n_in, H, W) in [-1, 1] -> (N, n_out, H, W) in [-1, 1] (tanh). n_in: 1 (the image); 1 + n_out: a boosting stage
    that also sees the previous stages' prediction (both trivial fields). cond_dim > 0: FiLM from a metadata vector
    after every encoder level and decoder block, one scale and bias per regular field (conditioning.py)."""

    def __init__(self, n_out=1, depth=8, fields=8, group="D4", kernel=3, dropout=True, n_in=1, cond_dim=0,
                 cond_hidden=64):
        super().__init__()
        _, enn = escnn()
        if depth < 5:
            raise ValueError("unet depth must be >= 5")
        self.depth, self.fields, self.group, self.n_out = depth, fields, group, n_out
        gs = self.gs = gspace(group)
        self.in_type = enn.FieldType(gs, n_in * [gs.trivial_repr])
        self.out_type = enn.FieldType(gs, n_out * [gs.trivial_repr])
        types = [enn.FieldType(gs, fields * m * [gs.regular_repr]) for m in _mult(depth)]
        pad = kernel // 2

        self.down = nn.ModuleList()
        for i in range(depth):
            tin = self.in_type if i == 0 else types[i - 1]
            norm = 0 < i < depth - 1                       # no norm on the first and the innermost layer
            layers = [] if i == 0 else [enn.LeakyReLU(tin, 0.2)]
            layers.append(enn.R2Conv(tin, types[i], kernel, padding=pad, stride=2, bias=not norm))
            if norm:
                layers.append(enn.InnerBatchNorm(types[i]))
            self.down.append(enn.SequentialModule(*layers))

        self.up = nn.ModuleList()                          # from the innermost level outwards
        for i in range(depth - 1, 0, -1):
            tin = types[i] if i == depth - 1 else types[i] + types[i]   # +: the concatenated skip
            block = nn.ModuleDict({"act": enn.ReLU(tin),
                                   "conv": enn.R2Conv(tin, types[i - 1], kernel, padding=pad, bias=False),
                                   "norm": enn.InnerBatchNorm(types[i - 1])})
            if dropout and 4 <= i <= depth - 2:            # the (depth - 5) middle blocks, as in the baseline
                block["drop"] = enn.FieldDropout(types[i - 1], 0.5)
            self.up.append(block)
        last = types[0] + types[0]
        self.final = nn.ModuleDict({"act": enn.ReLU(last), "conv": enn.R2Conv(last, self.out_type, kernel,
                                                                               padding=pad)})
        self.film = None
        if cond_dim:                                       # after it all: the networks without it are unchanged
            from model.conditioning import MetaFiLM
            g = gs.fibergroup.order()
            levels = [t.size // g for t in types] + [types[i - 1].size // g for i in range(depth - 1, 0, -1)]
            self.film = MetaFiLM(cond_dim, levels, cond_hidden, g)

    @staticmethod
    def _upsample(g, size):
        _, enn = escnn()
        return enn.R2Upsampling(g.type, size=tuple(size), mode="bilinear", align_corners=True)(g)

    @property
    def types(self):
        """The field type of each encoder level (finest first)."""
        return [layer.out_type for layer in self.down]

    def _film(self, cond):
        return self.film(cond) if self.film is not None else None

    def encode(self, x, cond=None):
        """The encoder's features, finest first (the last is the bottleneck): GeometricTensors."""
        _, enn = escnn()
        film = self._film(cond)
        g = enn.GeometricTensor(x, self.in_type)
        feats = []
        for level, layer in enumerate(self.down):
            g = layer(g)
            if film is not None:
                g = enn.GeometricTensor(self.film.apply(g.tensor, level, film), g.type)
            feats.append(g)
        return feats

    def decode(self, feats, size, cond=None):
        """The decoder: features of every level (as encode gives them) -> (N, n_out, *size) in [-1, 1]."""
        _, enn = escnn()
        film = self._film(cond)
        skips = list(feats)
        g = skips.pop()
        for k, block in enumerate(self.up):
            skip = skips.pop()
            g = block["norm"](block["conv"](self._upsample(block["act"](g), skip.shape[-2:])))
            if "drop" in block:
                g = block["drop"](g)
            if film is not None:
                g = enn.GeometricTensor(self.film.apply(g.tensor, self.depth + k, film), g.type)
            g = enn.tensor_directsum([g, skip])
        g = self.final["conv"](self._upsample(self.final["act"](g), size))
        return torch.tanh(g.tensor)

    def forward(self, x, cond=None):
        return self.decode(self.encode(x, cond), x.shape[-2:], cond)

    def export(self):
        """The same network in plain PyTorch, for inference (eval mode: dropout is left out)."""
        return ExportedUNet(self)


class ExportedUNet(nn.Module):
    """EquivariantUNet.export(): escnn's export() of every layer (Conv2d, BatchNorm2d, ReLU, ...)."""

    def __init__(self, unet):
        super().__init__()
        unet = unet.eval()
        self.depth = unet.depth
        self.down = nn.ModuleList([layer.export() for layer in unet.down])
        self.up = nn.ModuleList([nn.Sequential(b["act"].export(), b["conv"].export(), b["norm"].export())
                                 for b in unet.up])
        self.final = nn.Sequential(unet.final["act"].export(), unet.final["conv"].export())
        self.film = getattr(unet, "film", None)            # plain PyTorch already (shared, not copied)

    @staticmethod
    def _up(x, size):
        return F.interpolate(x, size=tuple(size), mode="bilinear", align_corners=True)

    def _film(self, cond):
        return self.film(cond) if self.film is not None else None

    def encode(self, x, cond=None):
        film = self._film(cond)
        feats, h = [], x
        for level, layer in enumerate(self.down):
            h = layer(h)
            if film is not None:
                h = self.film.apply(h, level, film)
            feats.append(h)
        return feats

    def decode(self, feats, size, cond=None):
        film = self._film(cond)
        skips = list(feats)
        h = skips.pop()
        for k, block in enumerate(self.up):
            skip = skips.pop()
            act, conv, norm = block
            h = norm(conv(self._up(act(h), skip.shape[-2:])))
            if film is not None:
                h = self.film.apply(h, self.depth + k, film)
            h = torch.cat([h, skip], 1)
        act, conv = self.final
        return torch.tanh(conv(self._up(act(h), size)))

    def forward(self, x, cond=None):
        return self.decode(self.encode(x, cond), x.shape[-2:], cond)


# ============================================================================ discriminator
class EquivariantPatchD(nn.Module):
    """Conditional PatchGAN: the input image and target channels (and the organelle's one-hot channels) as
    trivial fields, an equivariant conv stack, GroupPooling, a 1x1 conv to a logit map. The map transforms as a
    scalar image, so its spatial mean is invariant. Takes and returns plain tensors."""

    def __init__(self, n_in=2, fields=8, n_layers=3, group="D4", kernel=3):
        super().__init__()
        _, enn = escnn()
        gs = self.gs = gspace(group)
        self.in_type = enn.FieldType(gs, n_in * [gs.trivial_repr])
        pad = kernel // 2
        layers, tin, mult = [], self.in_type, 1
        t = enn.FieldType(gs, fields * [gs.regular_repr])
        layers += [enn.R2Conv(tin, t, kernel, padding=pad, stride=2), enn.LeakyReLU(t, 0.2)]
        tin = t
        for n in range(1, n_layers + 1):
            mult = min(2 ** n, 8)
            t = enn.FieldType(gs, fields * mult * [gs.regular_repr])
            layers += [enn.R2Conv(tin, t, kernel, padding=pad, stride=2 if n < n_layers else 1, bias=False),
                       enn.InnerBatchNorm(t), enn.LeakyReLU(t, 0.2)]
            tin = t
        pool = enn.GroupPooling(tin)
        layers += [pool, enn.R2Conv(pool.out_type, enn.FieldType(gs, [gs.trivial_repr]), 1)]
        self.model = enn.SequentialModule(*layers)

    def forward(self, x):
        _, enn = escnn()
        return self.model(enn.GeometricTensor(x, self.in_type)).tensor


# ============================================================================ sizes and builders
def params(module):
    return sum(p.numel() for p in module.parameters())


@functools.lru_cache(maxsize=32)
def fit_fields(kind, target, group, kernel, depth, n_io, layers=3):
    """The number of first-level regular fields whose network has about `target` parameters. The count is a
    quadratic in the fields (every layer scales with them), so three small networks give it exactly."""
    def count(f):
        if kind == "G":
            return params(EquivariantUNet(n_io, depth, f, group, kernel, dropout=False))
        return params(EquivariantPatchD(n_io, f, layers, group, kernel))
    y = [count(f) for f in (1, 2, 3)]
    a = (y[2] - 2 * y[1] + y[0]) / 2                     # y(f) = a f^2 + b f + c
    b = y[1] - y[0] - 3 * a
    c = y[0] - a - b
    f = (-b + math.sqrt(b * b - 4 * a * (c - target))) / (2 * a)
    best = max(1, round(f))
    return best, int(a * best * best + b * best + c)


def baseline_counts(cfg, n_out, d_in):
    """Parameters of the baseline networks of this config (what the equivariant ones are sized to)."""
    from model.networks import PatchDiscriminator, UNetGenerator
    depth = cfg.unet_depth or 8
    return (params(UNetGenerator(1, n_out, depth, cfg.ngf, cfg.norm, cfg.dropout)),
            params(PatchDiscriminator(d_in, cfg.ndf, cfg.d_layers, cfg.norm)))


def build(cfg, n_out, d_in, log=None, discriminator=True, n_in=1, cond_dim=0):
    """(generator, discriminator, report) of an equivariant config; discriminator=False (model.arch unet): no
    discriminator (None), and none is sized. n_in: the generator's input channels (1 + n_out: a boosting stage);
    cond_dim: the length of the metadata vector it is conditioned on (0: none)."""
    depth = depth_for(cfg.patch_size, cfg.unet_depth)
    g_target, d_target = baseline_counts(cfg, n_out, d_in)
    g_fields = cfg.eq_fields or fit_fields("G", g_target, cfg.group, cfg.eq_kernel, depth, n_out)[0]
    G = EquivariantUNet(n_out, depth, g_fields, cfg.group, cfg.eq_kernel, cfg.dropout, n_in=n_in, cond_dim=cond_dim,
                        cond_hidden=getattr(cfg, "meta_hidden", 64))
    D = d_fields = None
    if discriminator:
        d_fields = cfg.eq_d_fields or fit_fields("D", d_target, cfg.group, cfg.eq_kernel, depth, d_in,
                                                 cfg.d_layers)[0]
        D = EquivariantPatchD(d_in, d_fields, cfg.d_layers, cfg.group, cfg.eq_kernel)
    report = {"group": cfg.group, "depth": depth, "g_fields": g_fields, "d_fields": d_fields,
              "g_params": params(G), "d_params": params(D) if D is not None else None, "g_baseline": g_target,
              "d_baseline": d_target, "exact_size": valid_size(cfg.patch_size, depth)}
    if log:
        log(f"equivariant ({cfg.group}): U-Net depth {depth} with {g_fields} regular fields in the first level "
            f"({report['g_params'] / 1e6:.2f}M params, baseline {g_target / 1e6:.2f}M)"
            + (f", PatchGAN {d_fields} fields ({report['d_params'] / 1e6:.3f}M, baseline {d_target / 1e6:.3f}M)"
               if D is not None else ", no discriminator"))
        if not report["exact_size"]:
            log(f"WARNING: patch_size {cfg.patch_size} isn't 2^{depth}*m+1: 90° equivariance is only approximate "
                f"(next exact size: {next_valid_size(cfg.patch_size, depth)})")
    return G, D, report
