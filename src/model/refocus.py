"""Refocusing in the latent space (refocus.enabled): the equivariant pix2pix whose encoder features carry a linear
representation of the defocus group.

A transmitted-light image doesn't determine its refocused versions (the camera loses the phase), so refocusing
isn't a function on images. Instead the encoder E (the equivariant U-Net's) is trained so that refocusing by δ µm
acts on its features as R(δ) = exp(δA), A skew-symmetric: rotations in planes of pairs of features. A bright-field
decoder D_BF that must predict the image at another focal plane, D_BF(R(δ)·E(I_z)) ≈ I_{z+δ}, forces the features to
keep the hidden phase information. The fluorescence decoder D_fluo (the U-Net's own) only sees features rotated back
to the best focus, R(−z)·E(I_z), with z the input's offset from it: the true one early in training (teacher
forcing, where it is known), then the focus head's estimate ẑ. Prediction: E -> ẑ -> R(−ẑ) -> D_fluo, which is
RefocusGenerator.forward, so everything that predicts with the generator (validation, whole images, the inference
command) refocuses.

Equivariance: R rotates pairs of whole regular fields (a, b) -> (cos θ a − sin θ b, sin θ a + cos θ b), the same
for every channel of the two fields, which commutes with the group (mixing channels inside a field would not). The
focus head pools each field over the group, then over space: ẑ is invariant. FiLM (modality_film) scales whole
fields and adds a constant per field (a constant vector is invariant under the regular representation).

Units: z and δ in µm where the stack's z step is known; studies without one (or with a placeholder step,
refocus.placeholder_z_steps) count in slices times a learned per-study scale (log-parametrised).

Operators (refocus.operator), both forward(features, delta, pixel_size=None) -> features:
  pointwise  rotate each pair of fields by ω·δ at every pixel (one ω per pair and level)
  spectral   Fresnel propagation is diagonal in Fourier space: each pair (a, b) is a complex field a + ib,
             multiplied in Fourier space by exp(i·δ·ω_j(|f|)), ω_j(|f|) = α_j |f|² + MLP(|f|)_j on a physical
             frequency grid (cycles/µm, from each input's pixel size), α_j = −πλ/n at the start (paraxial Fresnel)
             and the MLP's last layer zero, so training starts from the physics. A radial multiplier keeps 90°
             rotations and flips exact on any square grid.
"""
from __future__ import annotations

import contextlib
import copy
import math

import torch
import torch.nn.functional as F
from torch import nn

from model.equivariant import ExportedUNet, _mult, escnn
from model.pix2pix import Pix2Pix, from_net, to_net
from preprocessing.triplets import MAX_STUDIES, MODALITIES   # study numbers index the learned scales


def modality_index(x, modality, film):
    """Modality indices (B,) for FiLM from a name (BF, PC, DIC), an index or a tensor of them; None without FiLM."""
    if film is None or modality is None:
        return None
    if isinstance(modality, str):
        modality = MODALITIES.index(modality)
    m = torch.as_tensor(modality, device=x.device).long()
    return m.expand(x.shape[0]) if m.ndim == 0 else m


def split_fields(n, inv_frac):
    """(invariant fields, pairs) of a level with n regular fields: about inv_frac of them unrotated, the rest
    in pairs (an odd one out joins the invariant ones)."""
    n_inv = min(n, math.ceil(inv_frac * n))
    if (n - n_inv) % 2:
        n_inv += 1
    return n_inv, (n - n_inv) // 2


# ============================================================================ the refocus operator
class PointwiseRefocus(nn.Module):
    """R(δ) on the encoder's features: at each level, n_inv fields stay as they are and each pair of fields (a, b)
    turns by ω·δ at every pixel; one learned, signed ω per pair and level (rad/µm), initialised log-uniform in
    [omega_min, omega_max] times 4^-level (coarser levels turn more slowly: defocus phase grows with frequency²).

    forward(features: list of (B, C_l, H_l, W_l), delta: (B,)) -> list; rotate_skips=False turns only the
    bottleneck (the last level)."""

    def __init__(self, fields, group_size, inv_frac=0.25, omega_min=0.1, omega_max=3.0, rotate_skips=True):
        super().__init__()
        self.fields, self.g, self.rotate_skips = list(fields), group_size, rotate_skips
        self.split = [split_fields(n, inv_frac) for n in self.fields]
        lo, hi = math.log(omega_min), math.log(omega_max)
        self.omega = nn.ParameterList([
            nn.Parameter(torch.exp(torch.empty(p).uniform_(lo, hi)) * 4.0 ** -level)
            for level, (_, p) in enumerate(self.split)])

    def rotated(self, level):
        return self.rotate_skips or level == len(self.fields) - 1

    def stats(self):
        """[(level, pairs, mean |ω| (rad/µm), strength = mean |ω|·4^level, turns)]: strength near 0 = collapsed."""
        out = []
        for level, w in enumerate(self.omega):
            m = float(w.detach().abs().mean()) if w.numel() else float("nan")
            out.append((level, w.numel(), m, m * 4.0 ** level, self.rotated(level)))
        return out

    def rotate(self, h, level, delta):
        n_inv, p = self.split[level]
        if p == 0 or not self.rotated(level):
            return h
        B, C, H, W = h.shape
        f = h.reshape(B, C // self.g, self.g, H, W)
        inv, a, b = f[:, :n_inv], f[:, n_inv:n_inv + p], f[:, n_inv + p:n_inv + 2 * p]
        theta = delta.to(h.dtype)[:, None] * self.omega[level].to(h.dtype)[None]            # (B, pairs)
        c, s = torch.cos(theta)[..., None, None, None], torch.sin(theta)[..., None, None, None]
        return torch.cat([inv, c * a - s * b, s * a + c * b], 1).reshape(B, C, H, W)

    def forward(self, features, delta, pixel_size=None):
        return [self.rotate(h, level, delta) for level, h in enumerate(features)]


class OmegaFunction(nn.Module):
    """ω_j(|f|) for `pairs` pairs: α_j |f|² + MLP(|f|)_j (paraxial), or with exact=True
    (α_j / α_0)·2π(sqrt((n/λ)² − f²) − n/λ) + MLP(|f|)_j; α_j starts at α_0 = −πλ/n (times 1 + jitter·N(0, 1)), the
    MLP's last layer at zero. fixed=True: the physics alone, frozen."""

    def __init__(self, pairs, wavelength=0.55, n_medium=1.33, exact=False, fixed=False, hidden=16, jitter=0.0):
        super().__init__()
        self.alpha0, self.k, self.exact = -math.pi * wavelength / n_medium, n_medium / wavelength, exact
        alpha = torch.full((pairs,), self.alpha0)
        if fixed:
            self.register_buffer("alpha", alpha)
            self.mlp = None
        else:
            self.alpha = nn.Parameter(alpha * (1 + jitter * torch.randn(pairs)) if jitter else alpha)
            self.mlp = nn.Sequential(nn.Linear(1, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                     nn.Linear(hidden, pairs))
            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, f, pairs=None):
        """f (...) in cycles/µm -> (ω (..., pairs) in rad/µm, propagating mask (...) or None)."""
        a = self.alpha if pairs is None else self.alpha[:pairs]
        if self.exact:
            prop = f < self.k
            physics = 2 * math.pi * (torch.sqrt((self.k ** 2 - f ** 2).clamp_min(0)) - self.k)
            w = (a / self.alpha0) * physics[..., None]
        else:
            prop, w = None, a * (f ** 2)[..., None]
        if self.mlp is not None:
            w = w + self.mlp(f[..., None])[..., :a.numel()]
        return w, prop


class SpectralRefocus(nn.Module):
    """R(δ) as a learned, physics-initialised radial Fourier multiplier: each pair of regular fields (a, b) is the
    complex field a + ib (channel by channel), reflect-padded by pad_frac of each side on all sides, multiplied by
    exp(i·δ·ω_j(|f|)) after fft2, cropped back after ifft2. The frequency grid is physical: |f| in cycles/µm from
    the input's pixel size times the level's stride (2^(level+1): level 0 is the first, stride-2, encoder output).
    One ω function for every level (its first `pairs` outputs), or one per level (per_level). Inputs without a
    pixel size use a learned one (log-parametrised, from unknown_pixel_um): pixel units with a free α for them."""

    def __init__(self, fields, group_size, inv_frac=0.25, rotate_skips=True, pad_frac=0.125, wavelength=0.55,
                 n_medium=1.33, exact=False, fixed=False, per_level=False, hidden=16, jitter=0.0, unknown_pixel=0.1):
        super().__init__()
        self.fields, self.g, self.rotate_skips, self.pad_frac = list(fields), group_size, rotate_skips, pad_frac
        self.split = [split_fields(n, inv_frac) for n in self.fields]
        pairs = [p for _, p in self.split]
        make = lambda n: OmegaFunction(max(n, 1), wavelength, n_medium, exact, fixed, hidden, jitter)
        self.omega = nn.ModuleList([make(n) for n in pairs]) if per_level else nn.ModuleList([make(max(pairs))])
        self.per_level = per_level
        self.log_pixel = nn.Parameter(torch.tensor(math.log(unknown_pixel)))

    def rotated(self, level):
        return self.rotate_skips or level == len(self.fields) - 1

    def omega_of(self, level):
        return self.omega[level] if self.per_level else self.omega[0]

    @torch.no_grad()
    def curves(self, level, f):
        """(ω (len(f), pairs), the physics' ω (len(f),)) of a level on frequencies f (cycles/µm)."""
        fn, p = self.omega_of(level), self.split[level][1]
        w, _ = fn(f, max(p, 1))
        physics = (2 * math.pi * (torch.sqrt((fn.k ** 2 - f ** 2).clamp_min(0)) - fn.k) if fn.exact
                   else fn.alpha0 * f ** 2)
        return w, physics

    def stats(self, f_max=2.0):
        """[(level, pairs, mean |ω| on 0..f_max cycles/µm, strength = that / the physics', turns)]."""
        f = torch.linspace(0.05, f_max, 64, device=self.log_pixel.device)
        out = []
        for level, (_, p) in enumerate(self.split):
            w, physics = self.curves(level, f)
            m = float(w[:, :max(p, 1)].abs().mean())
            out.append((level, p, m, m / float(physics.abs().mean()), self.rotated(level)))
        return out

    def pixel(self, pixel_size, batch, device):
        """µm per input pixel (B,): the given ones, the learned one where unknown."""
        learned = self.log_pixel.exp()
        if pixel_size is None:
            return learned.expand(batch).to(device)
        px = torch.as_tensor(pixel_size, dtype=torch.float32, device=device).expand(batch)
        return torch.where(torch.isfinite(px) & (px > 0), px, learned)

    def propagate(self, h, level, delta, px):
        n_inv, p = self.split[level]
        if p == 0 or not self.rotated(level):
            return h
        B, C, H, W = h.shape
        with torch.autocast(device_type=h.device.type, enabled=False):
            f5 = h.float().reshape(B, C // self.g, self.g, H, W)
            inv, ab = f5[:, :n_inv], f5[:, n_inv:n_inv + 2 * p].reshape(B, 2 * p * self.g, H, W)
            ph, pw = min(round(self.pad_frac * H), H - 1), min(round(self.pad_frac * W), W - 1)
            if ph or pw:
                ab = F.pad(ab, (pw, pw, ph, ph), mode="reflect")
            Hp, Wp = ab.shape[-2:]
            ab = ab.reshape(B, 2, p, self.g, Hp, Wp)
            c = torch.complex(ab[:, 0], ab[:, 1])                                       # (B, p, g, Hp, Wp)
            fy = torch.fft.fftfreq(Hp, device=h.device)[:, None]
            fx = torch.fft.fftfreq(Wp, device=h.device)[None, :]
            f = torch.sqrt(fy ** 2 + fx ** 2)[None] / (px * 2.0 ** (level + 1))[:, None, None]   # (B, Hp, Wp)
            w, prop = self.omega_of(level)(f, p)                                         # (B, Hp, Wp, p)
            phase = delta.float()[:, None, None, None] * w
            mult = torch.polar(torch.ones_like(phase) if prop is None else prop[..., None].float().expand_as(phase),
                               phase).permute(0, 3, 1, 2)[:, :, None]                    # (B, p, 1, Hp, Wp)
            c = torch.fft.ifft2(torch.fft.fft2(c) * mult)
            a, b = c.real, c.imag
            if ph or pw:
                a, b = a[..., ph:ph + H, pw:pw + W], b[..., ph:ph + H, pw:pw + W]
            out = torch.cat([inv, a, b], 1).reshape(B, C, H, W)
        return out.to(h.dtype)

    def forward(self, features, delta, pixel_size=None):
        px = self.pixel(pixel_size, delta.shape[0], delta.device)
        return [self.propagate(h, level, delta, px) for level, h in enumerate(features)]


OPERATORS = {"pointwise": PointwiseRefocus, "spectral": SpectralRefocus}


def make_operator(cfg, fields, group_size):
    if cfg.refocus_operator not in OPERATORS:
        raise SystemExit(f"refocus.operator {cfg.refocus_operator}: choose from {list(OPERATORS)}")
    if cfg.refocus_operator == "spectral":
        return SpectralRefocus(fields, group_size, cfg.refocus_inv_frac, cfg.refocus_rotate_skips,
                               cfg.refocus_pad_frac, cfg.refocus_wavelength_um, cfg.refocus_refractive_index,
                               cfg.refocus_spectral_exact, cfg.refocus_fixed_physics, cfg.refocus_spectral_per_level,
                               cfg.refocus_spectral_hidden, cfg.refocus_alpha_jitter, cfg.refocus_unknown_pixel_um)
    return PointwiseRefocus(fields, group_size, cfg.refocus_inv_frac, cfg.refocus_omega_min, cfg.refocus_omega_max,
                            cfg.refocus_rotate_skips)


# ============================================================================ heads
def group_pool(h, group_size):
    """Max over each regular field's channels: (B, F*|G|, H, W) -> (B, F, H, W), invariant fields."""
    B, C, H, W = h.shape
    return h.reshape(B, C // group_size, group_size, H, W).amax(2)


class FocusHead(nn.Module):
    """Bottleneck -> group pooling -> global average pooling -> MLP -> ẑ (B,): the input's offset from the best
    focus, invariant."""

    def __init__(self, fields, group_size, hidden=64):
        super().__init__()
        self.g = group_size
        self.mlp = nn.Sequential(nn.Linear(fields, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, h):
        return self.mlp(group_pool(h, self.g).mean((2, 3)))[:, 0]


class ModalityFiLM(nn.Module):
    """Per-field scale and bias from the modality, for each level listed: h -> (1 + γ) h + β with γ, β the same
    for every channel of a field. Starts as the identity."""

    def __init__(self, fields, group_size, n_modalities=len(MODALITIES)):
        super().__init__()
        self.fields, self.g = list(fields), group_size
        self.offsets = [0]
        for n in self.fields:
            self.offsets.append(self.offsets[-1] + n)
        self.embed = nn.Embedding(n_modalities, 2 * self.offsets[-1])
        nn.init.zeros_(self.embed.weight)

    def forward(self, h, level, modality):
        if modality is None:
            raise ValueError("refocus.modality_film: the input's modality is needed")
        B, C, H, W = h.shape
        e = self.embed(modality.to(h.device))
        lo, hi, n = self.offsets[level], self.offsets[level + 1], self.offsets[-1]
        gamma, beta = e[:, lo:hi], e[:, n + lo:n + hi]
        f = h.reshape(B, C // self.g, self.g, H, W)
        return ((1 + gamma)[:, :, None, None, None] * f + beta[:, :, None, None, None]).reshape(B, C, H, W)


# ============================================================================ bright-field decoder
class EquivariantDecoder(nn.Module):
    """A U-Net decoder over given encoder features (the skip structure of EquivariantUNet's) with its own width:
    `fields` regular fields at the finest level (x2 per level, up to x8), n_out trivial outputs, tanh."""

    def __init__(self, enc_types, fields, n_out=1, kernel=3):
        super().__init__()
        _, enn = escnn()
        gs = enc_types[0].gspace
        depth = len(enc_types)
        self.types = [enn.FieldType(gs, fields * m * [gs.regular_repr]) for m in _mult(depth)]
        self.fields = [fields * m for m in _mult(depth)][:depth - 1]     # FiLM levels: each block's output
        pad = kernel // 2
        self.up = nn.ModuleList()
        for i in range(depth - 1, 0, -1):
            tin = enc_types[i] if i == depth - 1 else self.types[i] + enc_types[i]
            self.up.append(nn.ModuleDict({"act": enn.ReLU(tin),
                                          "conv": enn.R2Conv(tin, self.types[i - 1], kernel, padding=pad, bias=False),
                                          "norm": enn.InnerBatchNorm(self.types[i - 1])}))
        last = self.types[0] + enc_types[0]
        self.out_type = enn.FieldType(gs, n_out * [gs.trivial_repr])
        self.final = nn.ModuleDict({"act": enn.ReLU(last),
                                    "conv": enn.R2Conv(last, self.out_type, kernel, padding=pad)})

    def forward(self, feats, size, film=None):
        """feats: GeometricTensors of every encoder level; film(tensor, block) -> tensor, or None."""
        _, enn = escnn()
        up = lambda g, s: enn.R2Upsampling(g.type, size=tuple(s), mode="bilinear", align_corners=True)(g)
        skips = list(feats)
        g = skips.pop()
        for k, block in enumerate(self.up):
            skip = skips.pop()
            g = block["norm"](block["conv"](up(block["act"](g), skip.shape[-2:])))
            if film is not None:
                g = enn.GeometricTensor(film(g.tensor, k), g.type)
            g = enn.tensor_directsum([g, skip])
        g = self.final["conv"](up(self.final["act"](g), size))
        return torch.tanh(g.tensor)


# ============================================================================ the generator
class RefocusGenerator(nn.Module):
    """E (the U-Net's encoder), R, the focus head, D_fluo (the U-Net's decoder), D_BF, the per-study scales.
    forward(x) predicts fluorescence: E -> ẑ -> R(−ẑ) -> D_fluo. Plain tensors in and out, in [-1, 1]."""

    def __init__(self, unet, cfg):
        super().__init__()
        self.unet = unet
        self.g = unet.gs.fibergroup.order()
        self.fields = [t.size // self.g for t in unet.types]
        self.R = make_operator(cfg, self.fields, self.g)
        self.focus = FocusHead(self.fields[-1], self.g, cfg.refocus_focus_hidden)
        self.bf = EquivariantDecoder(unet.types, max(1, round(unet.fields * cfg.refocus_bf_width)), 1, cfg.eq_kernel)
        self.log_scale = nn.Parameter(torch.full((MAX_STUDIES,), math.log(cfg.refocus_unit_scale_init)))
        n_enc = len(self.fields)
        self.film = ModalityFiLM(self.fields + self.bf.fields, self.g) if cfg.refocus_modality_film else None
        self._bf_film = None if self.film is None else (lambda h, k, m: self.film(h, n_enc + k, m))
        self.depth, self.n_out = unet.depth, unet.n_out
        self.modality = None                              # the modality forward() uses when none is given (FiLM)
        self.pixel_size = None                            # µm per input pixel forward() uses (spectral operator)

    # ---- parts
    def encode(self, x, modality=None):
        """The encoder's features (plain tensors), finest first, with FiLM after each level."""
        _, enn = escnn()
        g = enn.GeometricTensor(x, self.unet.in_type)
        feats = []
        for level, layer in enumerate(self.unet.down):
            g = layer(g)
            if self.film is not None:
                g = enn.GeometricTensor(self.film(g.tensor, level, modality), g.type)
            feats.append(g.tensor)
        return feats

    def _geometric(self, feats):
        _, enn = escnn()
        return [enn.GeometricTensor(h, t) for h, t in zip(feats, self.unet.types)]

    def decode_fluo(self, feats, size):
        return self.unet.decode(self._geometric(feats), size)

    def decode_bf(self, feats, size, modality=None):
        film = None if self._bf_film is None else (lambda h, k: self._bf_film(h, k, modality))
        return self.bf(self._geometric(feats), size, film)

    def scale(self, study, z_step):
        """µm per slice: the stack's z step, or its study's learned scale where that is NaN."""
        learned = self.log_scale[study.long().clamp(0, MAX_STUDIES - 1)].exp()
        return torch.where(torch.isfinite(z_step), z_step, learned)

    def forward(self, x, modality=None, pixel_size=None):
        m = modality_index(x, self.modality if modality is None else modality, self.film)
        feats = self.encode(x, m)
        zhat = self.focus(feats[-1])
        px = self.pixel_size if pixel_size is None else pixel_size
        return self.decode_fluo(self.R(feats, -zhat, px), x.shape[-2:])

    def refocus_parameters(self):
        """What pretrain_refocus trains: everything but D_fluo (the U-Net's decoder)."""
        fluo = {id(p) for m in (self.unet.up, self.unet.final) for p in m.parameters()}
        return [p for p in self.parameters() if id(p) not in fluo]

    def export(self):
        return ExportedRefocus(self)


class ExportedRefocus(nn.Module):
    """RefocusGenerator.export(): the U-Net exported to plain PyTorch; R, the focus head and FiLM are plain
    already. The fluorescence path only (D_BF is for training)."""

    def __init__(self, gen):
        super().__init__()
        self.unet = ExportedUNet(gen.unet)
        self.R, self.focus = copy.deepcopy(gen.R), copy.deepcopy(gen.focus)
        self.film = copy.deepcopy(gen.film)
        self.modality, self.pixel_size = gen.modality, gen.pixel_size

    def forward(self, x, modality=None, pixel_size=None):
        m = modality_index(x, self.modality if modality is None else modality, self.film)
        feats, h = [], x
        for level, layer in enumerate(self.unet.down):
            h = layer(h)
            if self.film is not None:
                h = self.film(h, level, m)
            feats.append(h)
        zhat = self.focus(feats[-1])
        px = self.pixel_size if pixel_size is None else pixel_size
        return self.unet.decode(self.R(feats, -zhat, px), x.shape[-2:])


# ============================================================================ training
def ssim(a, b):
    from torchmetrics.functional.image import structural_similarity_index_measure
    return structural_similarity_index_measure(a.float(), b.float(), data_range=1.0)


class RefocusPix2Pix(Pix2Pix):
    """Pix2Pix with the refocusing generator. train.stage pretrain_refocus trains E, R, D_BF, the focus head (and
    scales, FiLM) on L_refocus + L_focus (+ L_cons); joint trains everything, adding the baseline's fluorescence
    losses (GAN + masked L1, unchanged) on D_fluo(R(−z_used)·E(I_z))."""

    def __init__(self, cfg, device, log=None, *, inference_only=False):
        super().__init__(cfg, device, log, inference_only=inference_only)
        self.G = RefocusGenerator(self.G, cfg).to(device)
        self.current = {"modality": None, "pixel_size": None}
        self.stage = cfg.stage
        if inference_only:
            return
        params = self.G.refocus_parameters() if self.stage == "pretrain_refocus" else list(self.G.parameters())
        self.opt_G = self._optimizer(params, cfg.lr)      # model.optimizer, weight_decay, training.lr_policy
        self.sched[0] = self._scheduler(self.opt_G)
        self.steps = 0
        if log:
            n = sum(p.numel() for p in params)
            log(f"refocus ({cfg.refocus_operator}, stage {self.stage}): E + D_fluo + D_BF + focus head "
                f"{sum(p.numel() for p in self.G.parameters()) / 1e6:.2f}M params, {n / 1e6:.2f}M trained; pairs "
                f"per level {[p for _, p in self.G.R.split]}, unrotated fields {[i for i, _ in self.G.R.split]}"
                f"{'' if cfg.refocus_rotate_skips else ', only the bottleneck rotates'}")

    def metric_higher(self):
        """pretrain_refocus validates the refocused bright field (val_refocus_l1, lower is better); joint, the
        fluorescence best_metric."""
        return False if self.cfg.stage == "pretrain_refocus" else super().metric_higher()

    # ---- prediction of an input with a modality (FiLM) and a pixel size (spectral operator)
    @contextlib.contextmanager
    def using_input(self, modality=None, pixel_size=None):
        """Predictions inside are of an input of this modality (BF, PC, DIC) and µm per pixel (at the network's
        resolution): what refocus.modality_film and the spectral operator need."""
        before = dict(self.current)
        self.current = {"modality": modality, "pixel_size": pixel_size}
        try:
            yield
        finally:
            self.current = before

    @torch.no_grad()
    def predict(self, x01, batch=16, modality=None, pixel_size=None):
        G = self.inference_generator()
        m = modality if modality is not None else self.current["modality"]
        px = pixel_size if pixel_size is not None else self.current["pixel_size"]
        part = lambda v, i: v[i:i + batch] if torch.is_tensor(v) and v.ndim else v
        out = []
        for i in range(0, len(x01), batch):
            with self._autocast():
                y = G(to_net(x01[i:i + batch].to(self.device)), part(m, i), part(px, i))
            if not y.isfinite().all():
                raise FloatingPointError("nonfinite refocus prediction")
            out.append(from_net(y).float().clamp(0, 1).cpu())
        return torch.cat(out)

    # ---- training
    def train_batch(self, batch):
        """One step on a DataLoader batch of TripletPatches items (each with k patches of one slice pair)."""
        k = batch["x"].shape[1]
        flat = {key: v.flatten(0, 1) if key in ("x", "y", "x2") else v.repeat_interleave(k, 0)
                for key, v in batch.items()}
        return self.train_step_refocus(flat)

    def _consistency(self, rotated, A2, modality):
        with torch.no_grad():
            target = self.G.encode(A2, modality)
        terms = [((r - t) ** 2).mean() / (t ** 2).mean().clamp_min(1e-8) for r, t in zip(rotated, target)]
        return sum(terms) / len(terms)

    def train_step_refocus(self, b):
        c, dev = self.cfg, self.device
        A = to_net(b["x"].to(dev, non_blocking=True))
        x2 = b["x2"].to(dev, non_blocking=True)
        modality = b["modality"].to(dev) if self.G.film is not None else None
        study, z_step = b["study"].to(dev), b["z_step"].to(dev).float()
        px = b["pixel_size"].to(dev).float() if "pixel_size" in b else None
        dz, dd, known = b["dz"].to(dev).float(), b["dd"].to(dev).float(), b["z_known"].to(dev).bool()
        self.G.train(); self.D.train()
        joint = self.stage == "joint"
        with self._autocast():
            feats = self.G.encode(A, modality)
            zhat = self.G.focus(feats[-1]).float()
            scale = self.G.scale(study, z_step)
            delta = scale * dd
            rotated = self.G.R(feats, delta, px)
            bf = from_net(self.G.decode_bf(rotated, A.shape[-2:], modality).float())
        loss_l1_bf = (bf - x2).abs().mean()
        loss_ssim = 1 - ssim(bf, x2)
        loss_ref = loss_l1_bf + c.refocus_w_ssim * loss_ssim
        z_true = scale.detach() * torch.nan_to_num(dz)                 # µm; the focus loss can't shrink the scale
        loss_focus = F.smooth_l1_loss(zhat[known], z_true[known]) if bool(known.any()) else zhat.sum() * 0
        loss_cons = self._consistency(rotated, to_net(x2), modality) if c.refocus_lambda_cons > 0 else zhat.sum() * 0
        loss_aux = c.refocus_lambda_refocus * loss_ref + c.refocus_lambda_focus * loss_focus \
            + c.refocus_lambda_cons * loss_cons
        out = {"loss_refocus_L1": loss_l1_bf.item(), "loss_refocus_SSIM": loss_ssim.item(),
               "loss_focus": loss_focus.item()}
        if c.refocus_lambda_cons > 0:
            out["loss_cons"] = loss_cons.item()

        if not joint:                                     # pretrain_refocus: no fluorescence, no discriminator
            self.opt_G.zero_grad(set_to_none=True)
            self.scaler.scale(loss_aux).backward()
            self.scaler.step(self.opt_G)
            self.scaler.update()
            self.steps += 1
            return out

        # ---- fluorescence: D_fluo(R(−z_used)·E(I_z)), the baseline's losses and masking
        tf = self.steps < c.refocus_teacher_forcing_steps
        zh = zhat.detach() if c.refocus_detach_zhat else zhat
        z_used = torch.where(known & tf, scale * torch.nan_to_num(dz), zh) if tf else zh
        y01, mask = b["y"], b["mask"]
        B = to_net(y01.to(dev, non_blocking=True))
        full = bool(mask.all())
        if self.n_out == 1 and not full:
            raise ValueError("one organelle: every patch needs its target")
        with self._autocast():
            fake = self.G.decode_fluo(self.G.R(feats, -z_used, px), A.shape[-2:])
        # the baseline's update (pix2pix.adversarial_step: D, then G on GAN + lambda_l1 * the reconstruction loss of
        # model.loss_*, real targets only), with the refocusing losses added to G's
        losses = self.adversarial_step(A, B, fake, full, mask, extra_G=loss_aux)
        self.steps += 1
        return {**losses, **out}

    def active_schedules(self):
        return self.sched[:1] if self.stage == "pretrain_refocus" else self.sched     # no D step in pretraining

    # ---- checkpoints: the step count drives teacher forcing
    def state_dict(self):
        return {**super().state_dict(), "steps": self.steps}

    def load_state_dict(self, state, generator_only=False):
        super().load_state_dict(state, generator_only)
        self.steps = state.get("steps", 0)
