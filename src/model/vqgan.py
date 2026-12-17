"""VQGAN as an image-to-image translator: transmitted light -> codes of a learned codebook -> fluorescence.

The papers (cards in docs/papers/vq, translation, losses):
  - Esser et al. 2021 (VQGAN), Table 7: a convolutional encoder E and decoder G without skip connections:
        E: conv -> m x {residual blocks, downsample} -> residual, non-local (self-attention), residual block
           -> GroupNorm, swish, conv to z_channels
        G: conv -> residual, non-local, residual block -> m x {residual blocks, upsample} -> GroupNorm, swish, conv
    f = 2^m: each code stands for an f x f patch. Loss (eq. 4-7): the reconstruction loss (L1 + perceptual) + the VQ
    loss + lambda x the GAN loss of a patch discriminator (Isola et al. 2017), lambda adaptive,
        lambda = |grad_GL L_rec| / (|grad_GL L_GAN| + 1e-6),  GL = G's last layer,
    so neither term's gradient swamps the other's, and lambda = 0 during a warm-up ("at least one epoch").
  - Rombach et al. 2022: f = 4 to 16 trade fidelity for compression; for pixel-level scores a mild f (4) keeps
    detail. The quantization sits between 1x1 projections from and to z_channels.
  - van den Oord et al. 2017, Yu et al. 2021, Fifty et al. 2024, Mentzer et al. 2023: the quantizers (quantize.py):
    codebook + commitment loss or EMA updates; factorised (code_dim < z_channels), l2-normalised codes; the rotation
    trick; or FSQ.
  - Zhang et al. 2018: the perceptual term, LPIPS (perceptual.py).
  - Chen et al. 2022 (VQ-I2I) and the Light My Cells 2024 winner (Le & Lundberg, a simplified VQGAN per organelle):
    a VQ autoencoder used as a translator, the codebook as the shared content between the domains.

Here E reads the transmitted-light image (1 channel, + the segmentation mask's), G writes one channel per organelle
(tanh, [-1, 1] as the other generators), and the losses are masked like the others': a missing target counts in
no term. The reconstruction loss is the run's ReconstructionLoss (model.loss_*: L1 by default, as VQGAN's) plus
vq.lpips x LPIPS. The discriminator is the pix2pix PatchGAN (model.ndf, d_layers, norm, gan_mode), conditional on
the input as pix2pix's (vq.disc_conditional; false: the target alone, as VQGAN's). It is trained from epoch
vq.disc_start on; before that, neither it nor the GAN term costs anything.

Normalisation: GroupNorm as the paper (vq.norm group) computes its statistics per tile, so overlapping tiles of a
whole image are normalised differently and can leave seams (Buglakova et al. 2025):
the Hann blending of the tiles hides most of it; vq.norm batch uses the training's running statistics instead.

The generator's forward is the image alone (traceable: inference/bundle.py packs a CV of VQGANs like any other);
forward_train also returns the VQ loss and the codebook statistics.

With model.equivariant the generator is vqgan_equivariant.py's (D4-equivariant: the same layout in escnn, FSQ on
regular fields or an orbit codebook, patches of 2^m k + 1 pixels); the discriminator, losses and training step here
are the same.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from model.base import ImageModel, load_module
from model.networks import GANLoss
from model.quantize import FSQ, VectorQuantizer
from preprocessing import wavelet


def norm_layer(kind, c):
    if kind == "batch":
        return nn.BatchNorm2d(c)
    return nn.GroupNorm(math.gcd(32, c), c, eps=1e-6)     # 32 groups as the paper's, fewer for narrow layers


class ResnetBlock(nn.Module):
    """norm, swish, 3x3 conv, norm, swish, dropout, 3x3 conv, + the input (a 1x1 conv when the width changes)."""

    def __init__(self, cin, cout, norm="group", dropout=0.0):
        super().__init__()
        self.norm1, self.conv1 = norm_layer(norm, cin), nn.Conv2d(cin, cout, 3, 1, 1)
        self.norm2, self.conv2 = norm_layer(norm, cout), nn.Conv2d(cout, cout, 3, 1, 1)
        self.dropout = nn.Dropout(dropout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(self.dropout(F.silu(self.norm2(h))))
        return self.skip(x) + h


class AttnBlock(nn.Module):
    """The non-local block: single-head self-attention over every position, + the input."""

    def __init__(self, c, norm="group"):
        super().__init__()
        self.norm = norm_layer(norm, c)
        self.qkv = nn.Conv2d(c, 3 * c, 1)
        self.proj = nn.Conv2d(c, c, 1)

    def forward(self, x):
        n, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(n, 3, c, h * w).transpose(-1, -2).unbind(1)   # (n, hw, c) each
        a = F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None])[:, 0]           # one head
        return x + self.proj(a.transpose(-1, -2).reshape(n, c, h, w))


class Downsample(nn.Module):
    """3x3 convolution of stride 2, padded on the right and bottom only (as VQGAN's): h -> h / 2."""

    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, 2, 0)

    def forward(self, x):
        return self.conv(F.pad(x, (0, 1, 0, 1)))


class Upsample(nn.Module):
    """Nearest-neighbour x2, then a 3x3 convolution."""

    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, 1, 1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))


def _middle(c, norm, attention, dropout):
    layers = [ResnetBlock(c, c, norm, dropout)]
    if attention:
        layers.append(AttnBlock(c, norm))
    return nn.Sequential(*layers, ResnetBlock(c, c, norm, dropout))


class Encoder(nn.Module):
    def __init__(self, in_ch, ch, ch_mult, res_blocks, z_channels, norm="group", attention=True, dropout=0.0):
        super().__init__()
        self.conv_in = nn.Conv2d(in_ch, ch, 3, 1, 1)
        layers, c = [], ch
        for i, mult in enumerate(ch_mult):
            for _ in range(res_blocks):
                layers.append(ResnetBlock(c, ch * mult, norm, dropout))
                c = ch * mult
            if i < len(ch_mult) - 1:
                layers.append(Downsample(c))
        self.down = nn.Sequential(*layers)
        self.mid = _middle(c, norm, attention, dropout)
        self.norm_out, self.conv_out = norm_layer(norm, c), nn.Conv2d(c, z_channels, 3, 1, 1)

    def forward(self, x):
        return self.conv_out(F.silu(self.norm_out(self.mid(self.down(self.conv_in(x))))))


class Decoder(nn.Module):
    def __init__(self, out_ch, ch, ch_mult, res_blocks, z_channels, norm="group", attention=True, dropout=0.0):
        super().__init__()
        c = ch * ch_mult[-1]
        self.conv_in = nn.Conv2d(z_channels, c, 3, 1, 1)
        self.mid = _middle(c, norm, attention, dropout)
        layers = []
        for i in reversed(range(len(ch_mult))):
            for _ in range(res_blocks + 1):               # one more than the encoder's, as VQGAN's
                layers.append(ResnetBlock(c, ch * ch_mult[i], norm, dropout))
                c = ch * ch_mult[i]
            if i > 0:
                layers.append(Upsample(c))
        self.up = nn.Sequential(*layers)
        self.norm_out, self.conv_out = norm_layer(norm, c), nn.Conv2d(c, out_ch, 3, 1, 1)

    def forward(self, z):
        return self.conv_out(F.silu(self.norm_out(self.up(self.mid(self.conv_in(z))))))


class VQGANGenerator(nn.Module):
    """E -> 1x1 projection to the codes' dimension -> quantizer -> 1x1 projection back -> G -> tanh."""

    def __init__(self, in_ch=1, out_ch=1, ch=64, ch_mult=(1, 2, 4), res_blocks=2, z_channels=64, attention=True,
                 norm="group", dropout=0.0, quantizer="vq", codebook_size=8192, code_dim=32, l2_norm=True,
                 beta=0.25, ema=0.0, estimator="rotation", fsq_levels=(8, 8, 8, 6, 5)):
        super().__init__()
        self.factor = 2 ** (len(ch_mult) - 1)
        self.depth = len(ch_mult) - 1                     # downsamplings (train.py logs it)
        self.encoder = Encoder(in_ch, ch, ch_mult, res_blocks, z_channels, norm, attention, dropout)
        if quantizer == "fsq":
            self.quantizer = FSQ(fsq_levels)
        else:
            self.quantizer = VectorQuantizer(codebook_size, code_dim, beta, l2_norm, ema, estimator)
        self.quant_conv = nn.Conv2d(z_channels, self.quantizer.dim, 1)
        self.post_quant_conv = nn.Conv2d(self.quantizer.dim, z_channels, 1)
        self.decoder = Decoder(out_ch, ch, ch_mult, res_blocks, z_channels, norm, attention, dropout)

    @classmethod
    def from_config(cls, cfg, n_in, n_out):
        return cls(n_in, n_out, cfg.vq_ch, tuple(cfg.vq_ch_mult), cfg.vq_res_blocks, cfg.vq_z_channels,
                   cfg.vq_attention, cfg.vq_norm, cfg.vq_dropout, cfg.vq_quantizer, cfg.vq_codebook_size,
                   cfg.vq_code_dim, cfg.vq_l2_norm, cfg.vq_beta, cfg.vq_ema, cfg.vq_estimator,
                   tuple(cfg.vq_fsq_levels))

    @property
    def last_layer(self):
        return self.decoder.conv_out.weight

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


class VQGAN(ImageModel):
    """The VQGAN generator and the PatchGAN, their optimisers and lr schedules, and one training step."""

    name = "vqgan"
    uses_discriminator = True

    def __init__(self, cfg, device, log=None, *, inference_only=False):
        super().__init__(cfg, device, log, inference_only=inference_only)
        if inference_only:
            return
        self.opt_G = self._optimizer(self.G.parameters(), cfg.lr)
        self.opt_D = self._optimizer(self.D.parameters(), cfg.lr_d or cfg.lr)
        self.sched = [self._scheduler(o) for o in (self.opt_G, self.opt_D)]
        self.gan = GANLoss(cfg.gan_mode).to(device)
        self.perceptual = None
        if cfg.vq_lpips:
            from model.perceptual import PerceptualLoss
            self.perceptual = PerceptualLoss(device)
        self.epoch = 0                                    # epochs done: the GAN term starts at vq.disc_start
        self.csv_extra = ["loss_vq", "loss_lpips", "vq_usage", "vq_perplexity", "d_weight"]

    def discriminator_inputs(self):
        """D sees one target channel (+ which organelle, for several) and, conditional, the input."""
        d_in = 1 if self.n_out == 1 else 1 + self.n_out
        if self.cfg.vq_disc_conditional:                 # the whole input, with its extra channels
            d_in += 1 + int(getattr(self.cfg, "segmentation_mask", False)) + wavelet.extra_channels(self.cfg)
        return d_in

    def describe(self):
        cfg, n_d = self.cfg, sum(p.numel() for p in self.D.parameters()) / 1e6
        order = getattr(self.G, "order", 0)               # equivariant: |G|, the copies of each regular field
        if cfg.vq_quantizer == "fsq":
            q = (f"FSQ levels {list(cfg.vq_fsq_levels)} per regular field (x {order} copies)" if order else
                 f"FSQ levels {list(cfg.vq_fsq_levels)} ({self.G.quantizer.k} codes)")
        else:
            size = f"{cfg.vq_codebook_size} x {order} copies" if order else f"{cfg.vq_codebook_size}"
            q = (f"{'orbit ' if order else ''}codebook {size} x {self.G.quantizer.dim}{' l2' if cfg.vq_l2_norm else ''}"
                 f"{f' EMA {cfg.vq_ema:g}' if cfg.vq_ema else ''}, {cfg.vq_estimator}, beta {cfg.vq_beta:g}")
        cond = "conditional " if cfg.vq_disc_conditional else ""
        return (f"{q}; {cond}PatchGAN {cfg.d_layers} layers ({n_d:.1f}M) from epoch "
                f"{cfg.vq_disc_start}, GAN {cfg.gan_mode} x {cfg.vq_disc_weight:g}"
                f"{' x adaptive' if cfg.vq_adaptive else ''}; {cfg.vq_codebook_weight:g} VQ + "
                f"{cfg.vq_lpips:g} LPIPS +")

    def generator_text(self):
        cfg = self.cfg
        width = (f"{self.G.fields} regular fields" if getattr(self.G, "order", 0) else f"width {cfg.vq_ch}")
        return (f"{f'{cfg.group}-equivariant ' if cfg.equivariant else ''}VQGAN f = {self.G.factor} ({width} x "
                f"{list(cfg.vq_ch_mult)}, {cfg.vq_res_blocks} residual blocks per level"
                f"{', attention' if cfg.vq_attention else ''})")

    def gan_active(self):
        return self.cfg.vq_disc_weight > 0 and self.epoch >= self.cfg.vq_disc_start

    def _judged(self, A, Y, present):
        """What D sees: each real channel of Y (with which organelle, for several), with the input if conditional."""
        cond = self.cfg.vq_disc_conditional
        if present is None:
            return torch.cat([A, Y], 1) if cond else Y
        n, c = present
        P = A.shape[-1]
        which = F.one_hot(c, self.n_out).to(Y.dtype)[:, :, None, None].expand(-1, -1, P, P)
        parts = [A[n].to(Y.dtype)] if cond else []
        return torch.cat(parts + [Y[n, c][:, None], which], 1)

    def _present(self, B, full, mask):
        if self.n_out == 1:
            return None
        real = torch.ones(B.shape[:2], dtype=torch.bool, device=self.device) if full else mask.to(self.device).bool()
        return real.nonzero(as_tuple=True)

    def adaptive_weight(self, nll, g_loss):
        """lambda = |grad of the reconstruction loss| / (|grad of the GAN loss| + 1e-6) at G's last layer (Esser et
        al. eq. 7), clamped to [0, 1e4] (no gradient). Both losses are scaled alike under mixed precision (their
        ratio doesn't change) so that small gradients don't vanish in float16."""
        s = self.scaler.get_scale() if self.amp else 1.0
        last = self.G.last_layer
        g_rec = torch.autograd.grad(nll * s, last, retain_graph=True)[0]
        g_gan = torch.autograd.grad(g_loss * s, last, retain_graph=True)[0]
        lam = g_rec.float().norm() / (g_gan.float().norm() + 1e-6 * s)
        return torch.nan_to_num(lam, nan=0.0, posinf=1e4).clamp(0.0, 1e4).detach()

    def train_step(self, x01, y01, mask=None, cond=None, pixel_weights=None):
        """One step on patches x01 (N, 1, P, P), y01 (N, C, P, P); mask (N, C): which target channels are real;
        pixel_weights (N, C, P, P): the L1's (preprocessing.target_variance). cond: unused (no metadata here)."""
        cfg = self.cfg
        A, B, full = self._targets(x01, y01, mask)
        m = None if full else mask
        present = self._present(B, full, mask)
        gan = self.gan_active()
        self.G.train(); self.D.train()

        # ---- G (E, codebook, decoder): reconstruction + LPIPS + VQ (+ lambda x GAN)
        for p in self.D.parameters():
            p.requires_grad_(False)
        self.opt_G.zero_grad(set_to_none=True)
        with self._autocast():
            fake, loss_vq, stats = self.G.forward_train(A)
        rec, parts = self.rec(fake, B, m, pixel_weights)
        nll = rec
        lp = None
        if self.perceptual is not None:
            with self._autocast():
                lp = self.perceptual(fake, B, m)
            nll = nll + cfg.vq_lpips * lp.float()
        loss_G = nll + cfg.vq_codebook_weight * loss_vq.float()
        out = {"loss_rec": rec.item(), "loss_vq": loss_vq.item(),
               **({"loss_lpips": lp.item()} if lp is not None else {}),
               **({f"rec_{t}": v.item() for t, v in parts.items()} if len(parts) > 1 else {})}
        if "usage" in stats:
            out.update(vq_usage=stats["usage"].item(), vq_perplexity=stats["perplexity"].item())
        if gan:
            with self._autocast():
                pred = self.D(self._judged(A, fake, present))
                g_loss = self.gan(pred, True)
            lam = self.adaptive_weight(nll, g_loss) if cfg.vq_adaptive else torch.ones((), device=self.device)
            loss_G = loss_G + cfg.vq_disc_weight * lam * g_loss
            out.update(loss_G_GAN=g_loss.item(), d_weight=lam.item())
        self.scaler.scale(loss_G).backward()
        self.scaler.step(self.opt_G)

        # ---- D: real pairs -> 1, generated pairs -> 0 (from vq.disc_start on)
        if gan:
            for p in self.D.parameters():
                p.requires_grad_(True)
            self.opt_D.zero_grad(set_to_none=True)
            with self._autocast():
                pred_fake = self.D(self._judged(A, fake.detach(), present))
                pred_real = self.D(self._judged(A, B, present))
                loss_D = 0.5 * (self.gan(pred_fake, False) + self.gan(pred_real, True))
            self.scaler.scale(loss_D).backward()
            self.scaler.step(self.opt_D)
            with torch.no_grad():
                vanilla = cfg.gan_mode == "vanilla"
                d_real = torch.sigmoid(pred_real.float()).mean() if vanilla else pred_real.float().mean()
                d_fake = torch.sigmoid(pred_fake.float()).mean() if vanilla else pred_fake.float().mean()
            out.update(loss_D=loss_D.item(), D_real=d_real.item(), D_fake=d_fake.item())
        self.scaler.update()
        return out

    def end_epoch(self, metric=None):
        super().end_epoch(metric)
        self.epoch += 1

    # ---- checkpoints
    def state_dict(self):
        return {"G": self.G.state_dict(), "D": self.D.state_dict(), "opt_G": self.opt_G.state_dict(),
                "opt_D": self.opt_D.state_dict(), "sched": self._sched_state(), "scaler": self.scaler.state_dict(),
                "epoch": self.epoch}

    def load_state_dict(self, state, generator_only=False):
        load_module(self.G, state["G"])
        if generator_only:
            return
        load_module(self.D, state["D"])
        self.opt_G.load_state_dict(state["opt_G"])
        self.opt_D.load_state_dict(state["opt_D"])
        self._load_sched(state["sched"])
        self.scaler.load_state_dict(state["scaler"])
        self.epoch = state.get("epoch", 0)
