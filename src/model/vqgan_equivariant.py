"""The D4-equivariant VQGAN generator (model.arch vqgan with model.equivariant: true): G(g.x) = g.G(x) for every
g of the group (model.group, D4 = 90° rotations and reflections), built from escnn as the equivariant pix2pix
(equivariant.py). The input is one trivial field (the grey-level image), the output one trivial field per
organelle, so both transform as images; every hidden layer holds regular fields (each |G| channels, which the group
permutes while it moves the pixels).

The layout is the plain VQGAN's (vqgan.py, Esser et al. Table 7), each op replaced by an equivariant counterpart:

    plain (vqgan.py)                         equivariant (here)
    3x3 / 1x1 conv                           R2Conv 3x3 / 1x1 between field types (escnn)
    GroupNorm (32 groups)                    FieldGroupNorm: groups of whole regular fields, one affine weight and
                                             bias per field shared by its |G| copies (vq.norm group)
    BatchNorm                                InnerBatchNorm: one mean / variance per regular field (vq.norm batch)
    swish                                    swish, pointwise (any pointwise function commutes with permutations)
    dropout                                  FieldDropout: whole fields
    stride-2 conv, padded right and bottom   R2Conv 3x3, stride 2, padding 1, on odd sizes (257 -> 129 -> 65)
    nearest x2 + conv                        bilinear (align_corners) to 2n - 1 + R2Conv: the inverse of the above
    self-attention                           q, k, v and the projection as 1x1 R2Convs; the dot product over the
                                             channels is invariant (both sides are permuted alike); no positions
    3x3 conv to the outputs                  1x1 R2Conv to one trivial field per organelle, then tanh
    quantizer                                FieldFSQ (default) or OrbitVQ, both below

Exactness: a stride-2 convolution keeps 90° equivariance exact only on odd sizes, so the patch must be
2^m * k + 1 with m = len(vq.ch_mult) - 1 downsamplings (257 for m = 2; config.py checks it). Nothing else in the
training changes: the PatchGAN, LPIPS, the losses and the D4 augmentation of the patches are the plain VQGAN's.

Quantizers on the regular fields of the latent:
    FieldFSQ  finite scalar quantization (Mentzer et al. 2023) with one level per field, shared by its |G| copies:
              elementwise, so a permutation of a field's channels commutes with it; equivariant for free.
    OrbitVQ   a codebook closed under the group: K learned base codes, each expanded to its |G| copies rho(g) c_k
              (rho = the regular representation, a permutation of each field's channels), nearest of the |G| K.
              The nearest code of rho(g) z is rho(g) times the nearest code of z. The codebook loss reaches c_k
              through the permutation, i.e. the feature is un-permuted, rho(g)^-1 z, before it moves c_k; with EMA
              updates the un-permuting is explicit. l2-normalisation and the rotation trick commute with
              permutations.
In floating point the encoder is equivariant to ~1e-6; a value that close to a rounding boundary (FSQ) or a feature
that close to two codes (VQ) can switch codes. That is rare (tests/test_vqgan_equivariant.py measures it), and the
quantizers themselves are exactly equivariant on exactly permuted inputs.

Width: vq.eq_fields regular fields in the first level (x vq.ch_mult per level). 8 fields = 64 channels for D4, the
plain generator's width and FLOPs at 0.09x its parameters (1.20M vs 14.13M); vq.eq_fields 0 = as many fields as give
its parameter count (±20%: 27 fields, 13.68M), ~11x its FLOPs. escnn rebuilds the filters at every training forward,
so a training step costs more than the FLOPs say (the equivariant U-Net: 2.1x at matched FLOPs). z_channels and
code_dim scale as in the plain one (z fields = eq_fields x z_channels / ch; orbit codes of code_dim / |G| fields).

Prediction: export() is the same network in plain PyTorch (escnn's export() of each R2Conv and InnerBatchNorm), so
base.inference_generator and inference/bundle.py use it as the equivariant U-Net's.
"""
from __future__ import annotations

import copy
import functools
import math

import torch
import torch.nn.functional as F
from torch import nn

from model.equivariant import escnn, gspace
from model.quantize import FSQ, nearest, rotate_to


# ============================================================================ building blocks
class Geo(nn.Module):
    """An escnn module on plain tensors (N, C, H, W) of its input type; export() = escnn's plain-PyTorch module."""

    def __init__(self, module):
        super().__init__()
        self.m = module

    def forward(self, x):
        _, enn = escnn()
        return self.m(enn.GeometricTensor(x, self.m.in_type)).tensor

    def export(self):
        return self.m.export()


class Fields:
    """Field types of one group: regular(n) and trivial(n), the group's order, and the R2Conv / norm factories."""

    def __init__(self, group):
        _, self.enn = escnn()
        self.gs = gspace(group)
        self.order = self.gs.fibergroup.order()
        self._he_scales = {}

    def regular(self, n):
        return self.enn.FieldType(self.gs, n * [self.gs.regular_repr])

    def trivial(self, n):
        return self.enn.FieldType(self.gs, n * [self.gs.trivial_repr])

    def conv(self, tin, tout, k, stride=1):
        # Each type here consists of copies of one representation. escnn's general
        # initializer builds a Python dictionary per coefficient (millions in a wide
        # layer). Every field pair uses the same basis in output/input field order.
        from escnn.nn.init import _generalized_he_init_variances

        conv = self.enn.R2Conv(tin, tout, k, padding=k // 2, stride=stride, initialize=False)
        key = (tin.representations[0].name, tout.representations[0].name, k)
        if key not in self._he_scales:
            unit = self.enn.R2Conv(tin.index_select([0]), tout.index_select([0]), k, initialize=False)
            self._he_scales[key] = _generalized_he_init_variances(unit.basisexpansion)
        # Repeating the input field multiplies each basis multiplicity by its count.
        scale = self._he_scales[key] / math.sqrt(len(tin.representations))
        with torch.no_grad():
            conv.weights.view(-1, scale.numel()).normal_().mul_(scale)
        return Geo(conv)

    def norm(self, kind, fields):
        if kind == "batch":
            return Geo(self.enn.InnerBatchNorm(self.regular(fields)))
        return FieldGroupNorm(fields, self.order)


class FieldGroupNorm(nn.Module):
    """GroupNorm whose groups are whole regular fields (gcd(32, fields) groups): the statistics of a group cover its
    fields' |G| copies and every position, so they are invariant; one weight and bias per field, shared by its
    copies."""

    def __init__(self, fields, order, eps=1e-6):
        super().__init__()
        self.groups, self.order, self.eps = math.gcd(32, fields), order, eps
        self.weight = nn.Parameter(torch.ones(fields))
        self.bias = nn.Parameter(torch.zeros(fields))

    def forward(self, x):
        return F.group_norm(x, self.groups, self.weight.repeat_interleave(self.order),
                            self.bias.repeat_interleave(self.order), self.eps)


class FieldDropout(nn.Module):
    """Dropout of whole regular fields (all |G| copies together), scaled by 1 / (1 - p) in training."""

    def __init__(self, p, order):
        super().__init__()
        self.p, self.order = p, order

    def forward(self, x):
        if not self.training or not self.p:
            return x
        n, c = x.shape[:2]
        keep = (torch.rand(n, c // self.order, 1, 1, device=x.device) >= self.p).to(x.dtype) / (1 - self.p)
        return x * keep.repeat_interleave(self.order, 1)


class ResnetBlock(nn.Module):
    """norm, swish, 3x3 R2Conv, norm, swish, field dropout, 3x3 R2Conv, + the input (a 1x1 R2Conv when the number
    of fields changes)."""

    def __init__(self, fs, fin, fout, norm="group", dropout=0.0):
        super().__init__()
        self.norm1, self.conv1 = fs.norm(norm, fin), fs.conv(fs.regular(fin), fs.regular(fout), 3)
        self.norm2, self.conv2 = fs.norm(norm, fout), fs.conv(fs.regular(fout), fs.regular(fout), 3)
        self.dropout = FieldDropout(dropout, fs.order)
        self.skip = fs.conv(fs.regular(fin), fs.regular(fout), 1) if fin != fout else nn.Identity()

    def forward(self, x):
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return self.skip(x) + h


class AttnBlock(nn.Module):
    """Single-head self-attention over every position: q, k, v and the projection are 1x1 R2Convs (each a set of
    regular fields), no positional encoding; + the input."""

    def __init__(self, fs, fields, norm="group"):
        super().__init__()
        self.norm = fs.norm(norm, fields)
        self.qkv = fs.conv(fs.regular(fields), fs.regular(3 * fields), 1)
        self.proj = fs.conv(fs.regular(fields), fs.regular(fields), 1)

    def forward(self, x):
        n, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(n, 3, c, h * w).transpose(-1, -2).unbind(1)   # (n, hw, c) each
        a = F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None])[:, 0]
        return x + self.proj(a.transpose(-1, -2).reshape(n, c, h, w))


class Downsample(nn.Module):
    """3x3 R2Conv of stride 2, padding 1: n -> (n + 1) / 2, exact for odd n."""

    def __init__(self, fs, fields):
        super().__init__()
        self.conv = fs.conv(fs.regular(fields), fs.regular(fields), 3, stride=2)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    """Bilinear (align_corners) to 2n - 1, the size Downsample came from, then a 3x3 R2Conv. On odd sizes the new
    grid keeps the old one's centre and symmetry, so the interpolation commutes with the group."""

    def __init__(self, fs, fields):
        super().__init__()
        self.conv = fs.conv(fs.regular(fields), fs.regular(fields), 3)

    def forward(self, x):
        h, w = x.shape[-2:]
        return self.conv(F.interpolate(x, size=(2 * h - 1, 2 * w - 1), mode="bilinear", align_corners=True))


def _middle(fs, fields, norm, attention, dropout):
    layers = [ResnetBlock(fs, fields, fields, norm, dropout)]
    if attention:
        layers.append(AttnBlock(fs, fields, norm))
    return nn.Sequential(*layers, ResnetBlock(fs, fields, fields, norm, dropout))


class Encoder(nn.Module):
    def __init__(self, fs, in_ch, fields, ch_mult, res_blocks, z_fields, norm="group", attention=True, dropout=0.0):
        super().__init__()
        self.conv_in = fs.conv(fs.trivial(in_ch), fs.regular(fields), 3)
        layers, f = [], fields
        for i, mult in enumerate(ch_mult):
            for _ in range(res_blocks):
                layers.append(ResnetBlock(fs, f, fields * mult, norm, dropout))
                f = fields * mult
            if i < len(ch_mult) - 1:
                layers.append(Downsample(fs, f))
        self.down = nn.Sequential(*layers)
        self.mid = _middle(fs, f, norm, attention, dropout)
        self.norm_out, self.conv_out = fs.norm(norm, f), fs.conv(fs.regular(f), fs.regular(z_fields), 3)

    def forward(self, x):
        return self.conv_out(F.silu(self.norm_out(self.mid(self.down(self.conv_in(x))))))


class Decoder(nn.Module):
    def __init__(self, fs, out_ch, fields, ch_mult, res_blocks, z_fields, norm="group", attention=True, dropout=0.0):
        super().__init__()
        f = fields * ch_mult[-1]
        self.conv_in = fs.conv(fs.regular(z_fields), fs.regular(f), 3)
        self.mid = _middle(fs, f, norm, attention, dropout)
        layers = []
        for i in reversed(range(len(ch_mult))):
            for _ in range(res_blocks + 1):               # one more than the encoder's, as VQGAN's
                layers.append(ResnetBlock(fs, f, fields * ch_mult[i], norm, dropout))
                f = fields * ch_mult[i]
            if i > 0:
                layers.append(Upsample(fs, f))
        self.up = nn.Sequential(*layers)
        self.norm_out, self.conv_out = fs.norm(norm, f), fs.conv(fs.regular(f), fs.trivial(out_ch), 1)

    def forward(self, z):
        return self.conv_out(F.silu(self.norm_out(self.up(self.mid(self.conv_in(z))))))


# ============================================================================ quantizers
def _field_stats(idx, codes_per_field):
    """(mean share of each field's codes used, mean perplexity) of per-field code indices idx (N, d, h, w)."""
    usage, perplexity = [], []
    for i in range(idx.shape[1]):
        counts = torch.unique(idx[:, i], return_counts=True)[1].float()
        p = counts / counts.sum()
        usage.append(len(counts) / codes_per_field[i])
        perplexity.append(torch.exp(-(p * torch.log(p)).sum()))
    return torch.tensor(usage).mean(), torch.stack(perplexity).mean()


class FieldFSQ(nn.Module):
    """FSQ (quantize.FSQ: Mentzer et al.'s bound and straight-through rounding) on len(levels) regular fields of
    `order` channels: every channel of field i has levels[i] values. Statistics per field (a field has levels[i] ^
    order codes; the whole latent's codebook is too large to index): the mean share used and the mean perplexity."""

    def __init__(self, levels, order):
        super().__init__()
        if len(levels) < 1 or min(levels) < 2:
            raise ValueError(f"fsq levels: each >= 2, got {levels}")
        self.levels, self.order = list(levels), order
        self.fsq = FSQ([lv for lv in levels for _ in range(order)])
        self.dim = len(levels) * order
        self.k = math.prod(lv ** order for lv in levels)
        self.register_buffer("basis", torch.tensor([[lv ** j for j in range(order)] for lv in levels],
                                                   dtype=torch.long), persistent=False)

    def forward(self, z):
        with torch.autocast(device_type=z.device.type, enabled=False):
            return self._quantize(z)

    def _quantize(self, z):
        fsq = self.fsq
        half = fsq._view(fsq.half_width)
        b = fsq.bound(z.float())
        q = (b + (torch.round(b) - b).detach()) / half
        if not self.training:
            return q.to(z.dtype), z.new_zeros(()), {}
        n, _, h, w = q.shape
        digits = torch.round(q.detach() * half + half).long().view(n, len(self.levels), self.order, h, w)
        idx = (digits * self.basis.view(1, len(self.levels), self.order, 1, 1)).sum(2)        # (N, d, h, w)
        used, perplexity = _field_stats(idx, [lv ** self.order for lv in self.levels])
        return q.to(z.dtype), z.new_zeros(()), {"indices": idx, "usage": used, "perplexity": perplexity}


def regular_permutations(gs, fields):
    """(order, fields x order) channel indices: rho(g) v = v[perm[g]] for the regular representation of each group
    element g on `fields` regular fields (gs.fibergroup.elements order)."""
    order = gs.fibergroup.order()
    rows = []
    for g in gs.fibergroup.elements:
        r = torch.as_tensor(gs.regular_repr(g)).round().long()                   # (order, order) permutation
        idx = r.argmax(1)                                                          # (r v)[i] = v[idx[i]]
        rows.append(torch.cat([f * order + idx for f in range(fields)]))
    return torch.stack(rows)


class OrbitVQ(nn.Module):
    """A codebook closed under the group (see the module docstring): k base codes of `fields` regular fields, each in
    its |G| copies; nearest of the |G| k (index c x |G| + g). Loss, l2 norm, EMA and estimator as
    quantize.VectorQuantizer's; the statistics count the base codes used."""

    def __init__(self, k, fields, gs, beta=0.25, l2_norm=False, ema=0.0, estimator="ste", eps=1e-5):
        super().__init__()
        if estimator not in ("ste", "rotation"):
            raise ValueError(f"estimator: ste or rotation, got {estimator!r}")
        self.order = gs.fibergroup.order()
        self.k, self.fields, self.dim = k, fields, fields * self.order
        self.beta, self.l2_norm, self.decay, self.estimator, self.eps = beta, l2_norm, ema, estimator, eps
        perm = regular_permutations(gs, fields)
        self.register_buffer("perm", perm, persistent=False)
        self.register_buffer("inverse", perm.argsort(1), persistent=False)       # rho(g)^-1 v = v[inverse[g]]
        weight = torch.randn(k, self.dim) if l2_norm else torch.empty(k, self.dim).uniform_(-1 / k, 1 / k)
        self.embedding = nn.Embedding(k, self.dim, _weight=weight)
        if ema:
            self.embedding.weight.requires_grad_(False)
            self.register_buffer("ema_count", torch.ones(k))
            self.register_buffer("ema_sum", self.embedding.weight.detach().clone())

    def codebook(self):
        """The base codes (k, dim), l2-normalised with vq.l2_norm."""
        w = self.embedding.weight
        return F.normalize(w, dim=1) if self.l2_norm else w

    def expanded(self, codes):
        """Every copy of every base code: (k x order, dim), row c x order + g = rho(g) c."""
        return codes[:, self.perm].reshape(-1, self.dim)

    @torch.no_grad()
    def _ema_update(self, z, idx):
        c, g = idx // self.order, idx % self.order
        z = torch.gather(z, 1, self.inverse[g])                                 # un-permuted: rho(g)^-1 z
        onehot_sum = torch.zeros_like(self.ema_sum).index_add_(0, c, z)
        count = torch.bincount(c, minlength=self.k).to(z.dtype)
        self.ema_count.mul_(self.decay).add_(count, alpha=1 - self.decay)
        self.ema_sum.mul_(self.decay).add_(onehot_sum, alpha=1 - self.decay)
        n = self.ema_count.sum()
        smoothed = (self.ema_count + self.eps) / (n + self.k * self.eps) * n
        self.embedding.weight.copy_(self.ema_sum / smoothed[:, None])

    def forward(self, z):
        with torch.autocast(device_type=z.device.type, enabled=False):
            return self._quantize(z)

    def _quantize(self, z):
        n, d, h, w = z.shape
        flat = z.float().permute(0, 2, 3, 1).reshape(-1, d)
        if self.l2_norm:
            flat = F.normalize(flat, dim=1)
        codes = self.expanded(self.codebook().float())
        idx = nearest(flat, codes)
        q = codes[idx]
        if not self.training:
            return q.view(n, h, w, d).permute(0, 3, 1, 2).to(z.dtype), z.new_zeros(()), {"indices": idx.view(n, h, w)}
        if self.decay:
            self._ema_update(flat.detach(), idx)
            q = self.expanded(self.codebook().float())[idx]
            loss = self.beta * F.mse_loss(flat, q.detach())
        else:                                             # the gradient reaches c through the permutation
            loss = F.mse_loss(q, flat.detach()) + self.beta * F.mse_loss(flat, q.detach())
        out = rotate_to(flat, q.detach()) if self.estimator == "rotation" else flat + (q - flat).detach()
        base = idx // self.order
        counts = torch.bincount(base, minlength=self.k).float()
        p = counts / counts.sum()
        stats = {"indices": idx.view(n, h, w), "usage": (counts > 0).float().mean(),
                 "perplexity": torch.exp(-(p * torch.log(p.clamp_min(1e-12))).sum())}
        return out.view(n, h, w, d).permute(0, 3, 1, 2).to(z.dtype), loss, stats


# ============================================================================ the generator
class EquivariantVQGANGenerator(nn.Module):
    """E -> 1x1 R2Conv to the quantizer's fields -> FieldFSQ / OrbitVQ -> 1x1 R2Conv back -> G -> tanh, on plain
    tensors: (N, in_ch, H, W) in [-1, 1] -> (N, out_ch, H, W) in [-1, 1], H and W = 2^depth k + 1."""

    def __init__(self, in_ch=1, out_ch=1, fields=8, ch_mult=(1, 2, 4), res_blocks=2, z_fields=8, attention=True,
                 norm="group", dropout=0.0, quantizer="fsq", codebook_size=8192, code_fields=4, l2_norm=True,
                 beta=0.25, ema=0.0, estimator="rotation", fsq_levels=(8, 8, 8, 6, 5), group="D4"):
        super().__init__()
        fs = Fields(group)
        self.group, self.fields, self.order = group, fields, fs.order
        self.factor = 2 ** (len(ch_mult) - 1)
        self.depth = len(ch_mult) - 1
        self.encoder = Encoder(fs, in_ch, fields, ch_mult, res_blocks, z_fields, norm, attention, dropout)
        if quantizer == "fsq":
            self.quantizer = FieldFSQ(fsq_levels, fs.order)
            q_fields = len(fsq_levels)
        else:
            self.quantizer = OrbitVQ(codebook_size, code_fields, fs.gs, beta, l2_norm, ema, estimator)
            q_fields = code_fields
        self.quant_conv = fs.conv(fs.regular(z_fields), fs.regular(q_fields), 1)
        self.post_quant_conv = fs.conv(fs.regular(q_fields), fs.regular(z_fields), 1)
        self.decoder = Decoder(fs, out_ch, fields, ch_mult, res_blocks, z_fields, norm, attention, dropout)

    @staticmethod
    def settings(cfg, fields):
        """The constructor's keyword arguments for a config and a first-level width in regular fields."""
        order = Fields(cfg.group).order
        return dict(fields=fields, ch_mult=tuple(cfg.vq_ch_mult), res_blocks=cfg.vq_res_blocks,
                    z_fields=max(1, round(fields * cfg.vq_z_channels / cfg.vq_ch)), attention=cfg.vq_attention,
                    norm=cfg.vq_norm, dropout=cfg.vq_dropout, quantizer=cfg.vq_quantizer,
                    codebook_size=cfg.vq_codebook_size, code_fields=max(1, cfg.vq_code_dim // order),
                    l2_norm=cfg.vq_l2_norm, beta=cfg.vq_beta, ema=cfg.vq_ema, estimator=cfg.vq_estimator,
                    fsq_levels=tuple(cfg.vq_fsq_levels), group=cfg.group)

    @classmethod
    def from_config(cls, cfg, n_in, n_out, log=None):
        """The generator of a config: vq.eq_fields regular fields, or (0) as many as match the plain generator's
        parameter count. Its report (fields, both parameter counts) is the generator's `report`."""
        baseline = plain_params(cfg, n_in, n_out)
        fields = cfg.vq_eq_fields or fit_fields(cfg, n_in, n_out, baseline)
        G = cls(n_in, n_out, **cls.settings(cfg, fields))
        n = sum(p.numel() for p in G.parameters())
        G.report = {"group": cfg.group, "g_fields": fields, "g_params": n, "g_baseline": baseline,
                    "exact_size": (cfg.patch_size - 1) % G.factor == 0}
        if log:
            log(f"equivariant ({cfg.group}) VQGAN: {fields} regular fields in the first level ({fields * G.order} "
                f"channels; {n / 1e6:.2f}M params, the plain VQGAN {baseline / 1e6:.2f}M: {n / baseline:.2f}x)")
        return G

    @property
    def last_layer(self):
        return self.decoder.conv_out.m.weights           # the R2Conv's free parameters (its filter is built from them)

    def encode(self, x):
        """(codes (N, dim, h, w), VQ loss, statistics) of inputs x (N, in_ch, H, W) in [-1, 1]."""
        return self.quantizer(self.quant_conv(self.encoder(x)))

    def decode(self, q):
        return torch.tanh(self.decoder(self.post_quant_conv(q)))

    def forward_train(self, x):
        q, loss, stats = self.encode(x)
        return self.decode(q), loss, stats

    def forward(self, x):
        return self.decode(self.encode(x)[0])

    def export(self):
        """The same network in plain PyTorch, in eval mode: each escnn module replaced by its export(), the rest
        (norms, attention, quantizer) shared with this one."""
        self.eval()
        return _plain(self).eval()


def _plain(module):
    if isinstance(module, Geo):
        return module.export()
    new = copy.copy(module)
    new._parameters, new._buffers = dict(module._parameters), dict(module._buffers)
    new._modules = {k: (_plain(v) if v is not None else None) for k, v in module._modules.items()}
    return new


# ============================================================================ sizes
def plain_params(cfg, n_in, n_out):
    """Parameters of the plain VQGAN generator of this config (what vq.eq_fields 0 matches)."""
    from model.vqgan import VQGANGenerator
    return sum(p.numel() for p in VQGANGenerator.from_config(cfg, n_in, n_out).parameters())


def fit_fields(cfg, n_in, n_out, target):
    """The first-level width (regular fields) whose generator has about `target` parameters: the count is close to a
    quadratic in the fields (every layer scales with them), so three small generators give it."""
    settings = EquivariantVQGANGenerator.settings(cfg, 1)
    del settings["fields"], settings["z_fields"]
    return _fit(tuple(sorted(settings.items())), cfg.vq_z_channels / cfg.vq_ch, n_in, n_out, target)


@functools.lru_cache(maxsize=16)
def _fit(key, z_ratio, n_in, n_out, target):
    def count(f):
        G = EquivariantVQGANGenerator(n_in, n_out, fields=f, z_fields=max(1, round(f * z_ratio)), **dict(key))
        return sum(p.numel() for p in G.parameters())
    y = [count(f) for f in (1, 2, 3)]
    a = (y[2] - 2 * y[1] + y[0]) / 2                     # y(f) = a f^2 + b f + c
    b = y[1] - y[0] - 3 * a
    c = y[0] - a - b
    return max(1, round((-b + math.sqrt(b * b - 4 * a * (c - target))) / (2 * a)))
