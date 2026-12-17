"""What the models share: the generator (plain or D4-equivariant), the discriminator for the models that have one,
optimiser, learning-rate schedule, mixed precision, prediction and checkpoints. pix2pix.py adds the adversarial
training step; unet.py trains the generator alone on the reconstruction loss; refocus.py (RefocusPix2Pix) adds
latent refocusing to pix2pix; vqgan.py (VQGAN) has a generator of its own, through a learned codebook.

Images are in [0, 1] outside the models and [-1, 1] inside the networks.

Networks (model.equivariant): false = networks.py (U-Net, PatchGAN); true = equivariant.py (D4-equivariant U-Net,
invariant PatchGAN), predicting with the generator exported to plain PyTorch (model.eq_export), re-exported when
the weights change, so prediction doesn't pay escnn's filter expansion.

Metadata (model.meta_features): the generator takes a second argument, the input's encoded metadata
(preprocessing/metadata.py), and FiLM layers use it (conditioning.py). Training batches carry it; for prediction,
predict(x, meta=...) per patch, or `with model.using_meta(raw):` for every patch of one image (evaluation,
inference). Without metadata (model.meta_features []) the generator is the plain one and using_meta does nothing.

Boosting (boost.prev): the generator is a BoostedGenerator (boost.py): the previous stages, frozen, plus a new
generator (1 + n_out input channels with boost.prev_input: the image and their prediction) whose last layer starts
at zero.

Learning-rate policies (cfg.lr_policy), stepped once per epoch, after validation:
    linear    constant for `epochs`, then linear decay to 0 over `epochs_decay` (pix2pix paper)
    cosine    cosine from lr to 0 over epochs + epochs_decay (Loshchilov & Hutter, SGDR)
    plateau   lr * plateau_factor when the validation metric hasn't improved for plateau_patience validations
    constant
"""
from __future__ import annotations

import contextlib
import math

import torch

from model.boost import BoostedGenerator, has_escnn, load_stage, zero_last_layer
from model.losses import ReconstructionLoss
from model.networks import PatchDiscriminator, UNetGenerator, init_weights
from model.spectral import otf_swap
from preprocessing import metadata as metadata_mod
from preprocessing import wavelet
from preprocessing.augment import fourier_mix
from validation.metrics import HIGHER_IS_BETTER


def unet_depth(cfg):
    depth = cfg.unet_depth or int(round(math.log2(cfg.patch_size)))
    if cfg.patch_size % (2 ** depth):
        raise SystemExit(f"patch_size {cfg.patch_size} must be divisible by 2**unet_depth = {2 ** depth}")
    return depth


CACHE_BUFFERS = ("filter", "expanded_bias")             # escnn convolutions' expanded weights (outside training)


def load_module(module, state):
    """module.load_state_dict(state) for plain and escnn networks alike. escnn's convolutions keep their expanded
    filters as buffers outside training mode (a new network has them, train() drops them, eval() rebuilds them), so a
    state saved in one mode lacks or has keys a network in the other mode expects: e.g. a pix2pix discriminator, only
    ever in training mode, saves none, while the one built to resume into has them. Those caches are left out of the
    load and rebuilt from the loaded weights; any other missing or unexpected key is still an error."""
    params = dict(module.named_parameters())
    cache = lambda k: k.rsplit(".", 1)[-1] in CACHE_BUFFERS and k not in params
    missing, unexpected = module.load_state_dict({k: v for k, v in state.items() if not cache(k)}, strict=False)
    bad_missing, bad_unexpected = [k for k in missing if not cache(k)], list(unexpected)
    if bad_missing or bad_unexpected:
        raise RuntimeError(f"loading {type(module).__name__}: missing keys {bad_missing}, unexpected keys "
                           f"{bad_unexpected}")
    mode = module.training                                # caches from the loaded weights (none in training mode)
    module.train(True)
    module.train(mode)
    return module


def make_networks(cfg, n_out, d_in, device, log=None, discriminator=False):
    """(G, D or None, report) of a config: the plain or equivariant U-Net (conditioned on metadata with
    model.meta_features; with boost.prev, the chain of the previous stages + a new one), or with arch vqgan the
    VQGAN generator (vqgan.py; equivariant: vqgan_equivariant.py), and the discriminator (d_in input channels)."""
    meta = metadata_mod.encoder_of(cfg)
    cond_dim = meta.dim if meta is not None else 0
    # a boosting stage with boost.prev_input also sees the previous stages' prediction: one channel per organelle
    n_in = 1 + n_out if (getattr(cfg, "boost_prev", "") and cfg.boost_prev_input) else 1
    n_in += int(getattr(cfg, "segmentation_mask", False))
    n_in += wavelet.extra_channels(cfg)
    seg = bool(getattr(cfg, "seg_head", False))           # model.seg_head: one mask channel per organelle more
    n_net = 2 * n_out if seg else n_out
    report = None
    D = None
    if getattr(cfg, "arch", "") == "vqgan":               # vqgan.py: encoder, quantizer, decoder; the PatchGAN
        if getattr(cfg, "equivariant", False):            # vqgan_equivariant.py (escnn); the PatchGAN stays plain
            from model.vqgan_equivariant import EquivariantVQGANGenerator
            G = EquivariantVQGANGenerator.from_config(cfg, n_in, n_out, log)
            report = G.report
        else:
            from model.vqgan import VQGANGenerator
            G = VQGANGenerator.from_config(cfg, n_in, n_out)
        if discriminator:
            D = PatchDiscriminator(d_in, cfg.ndf, cfg.d_layers, cfg.norm)
            init_weights(D)
        return G.to(device), (D.to(device) if D is not None else None), report
    if getattr(cfg, "equivariant", False):                # escnn networks, their own initialisation
        from model import equivariant
        G, D, report = equivariant.build(cfg, n_net, d_in, log, discriminator=discriminator, n_in=n_in,
                                         cond_dim=cond_dim)
    else:
        G = UNetGenerator(n_in, n_net, unet_depth(cfg), cfg.ngf, cfg.norm, cfg.dropout, cond_dim, cfg.meta_hidden)
        init_weights(G)
        if discriminator:
            D = PatchDiscriminator(d_in, cfg.ndf, cfg.d_layers, cfg.norm)
            init_weights(D)
    if seg:
        from model.seghead import MaskedGenerator
        G = MaskedGenerator(G, n_out, float(getattr(cfg, "seg_gate", 0.0) or 0.0))
        if log:
            log(f"segmentation head: {n_out} mask channels more (Otsu masks of the targets, BCE + Dice x "
                f"{cfg.loss_seg:g}){f', predictions gated by mask^{cfg.seg_gate:g}' if cfg.seg_gate else ''}")
    if getattr(cfg, "boost_prev", ""):
        zero_last_layer(G)                                # the new stage starts as the identity: F_k = F_{k-1}
        G = BoostedGenerator(load_stage(cfg.boost_prev, cfg, device), G, cfg.boost_shrinkage, cfg.boost_prev_input)
        if log:
            log(f"boosting: stage {G.stages}, on top of {cfg.boost_prev} (frozen), shrinkage {cfg.boost_shrinkage:g}"
                f"{', the new stage also sees their prediction' if cfg.boost_prev_input else ''}")
    return G.to(device), (D.to(device) if D is not None else None), report


def to_net(x):
    return x * 2 - 1


def from_net(x):
    return (x + 1) / 2


class ImageModel:
    """Base of Pix2Pix, UNet, RefocusPix2Pix and VQGAN: subclasses build their optimisers with _optimizer /
    _scheduler and define train_step and the extra parts of their checkpoints."""

    name = "model"
    uses_discriminator = False                            # Pix2Pix: build D next to G

    def __init__(self, cfg, device, log=None, *, inference_only=False):
        self.cfg, self.device = cfg, device
        self.n_out = len(cfg.organelles)
        self.d_in = self.discriminator_inputs()
        self.equivariant, self.report, self._exported = bool(getattr(cfg, "equivariant", False)), None, None
        self.meta = metadata_mod.encoder_of(cfg)          # None without model.meta_features
        self._cond = None                                 # the encoded metadata predict() uses (using_meta)
        self.G, D, self.report = make_networks(cfg, self.n_out, self.d_in, device, log,
                                               self.uses_discriminator and not inference_only)
        if D is not None:                                 # only models with a discriminator have a D attribute
            self.D = D
        if self.meta is not None:
            self._missing = torch.from_numpy(self.meta.missing).to(device)
            self._owner = torch.from_numpy(self.meta.owner).to(device)
        self.rec = ReconstructionLoss(cfg)
        self.target_denoiser = None                       # preprocessing.target_denoise: set by training (denoise.py)
        self.amp = bool(cfg.amp) and device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.sched = []

    def discriminator_inputs(self):
        """Input channels of D: the input (+ its segmentation_mask and wavelet channels), one target (+ which
        organelle, for several)."""
        d_in = 2 if self.n_out == 1 else 2 + self.n_out
        return d_in + int(getattr(self.cfg, "segmentation_mask", False)) + wavelet.extra_channels(self.cfg)

    def generator_text(self):
        """The generator in a few words, for the run's log."""
        return f"U-Net depth {self.G.depth}"

    # ---- optimisers and schedules
    def _optimizer(self, params, lr):
        cls = torch.optim.AdamW if self.cfg.optimizer == "adamw" else torch.optim.Adam
        params = [p for p in params if p.requires_grad]      # not a boosting chain's frozen stages
        return cls(params, lr=lr, betas=(self.cfg.beta1, 0.999), weight_decay=self.cfg.weight_decay)

    def _rule(self):
        """The LambdaLR factor of epoch e for the linear / cosine / constant policies."""
        cfg = self.cfg
        if cfg.lr_policy == "linear":
            return lambda e: 1.0 - max(0, e + 1 - cfg.epochs) / float(cfg.epochs_decay + 1)
        if cfg.lr_policy == "cosine":
            total = max(1, cfg.epochs + cfg.epochs_decay)
            return lambda e: 0.5 * (1 + math.cos(math.pi * min(e, total) / total))
        return lambda e: 1.0

    def metric_higher(self):
        """Whether the validation metric given to end_epoch (and early stopping) is better when higher."""
        return HIGHER_IS_BETTER[self.cfg.best_metric]

    def _scheduler(self, opt):
        cfg = self.cfg
        if cfg.lr_policy == "plateau":
            return torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max" if self.metric_higher() else "min",
                                                              factor=cfg.plateau_factor,
                                                              patience=cfg.plateau_patience)
        return torch.optim.lr_scheduler.LambdaLR(opt, self._rule())

    def active_schedules(self):
        return self.sched

    def end_epoch(self, metric=None):
        """Step the schedules; `metric` is the epoch's validation metric (None if it wasn't validated), which only
        the plateau policy uses."""
        for s in self.active_schedules():
            if isinstance(s, torch.optim.lr_scheduler.ReduceLROnPlateau):
                if metric is not None:
                    s.step(metric)
            else:
                s.step()

    @property
    def lr(self):
        return self.opt_G.param_groups[0]["lr"]

    def _autocast(self):
        return torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=self.amp)

    def _targets(self, x01, y01, mask):
        """Training inputs and targets in [-1, 1] on the device, and whether every target channel is real. Training
        only, all on the device: the inputs' transfer functions swapped within the batch (preprocessing.aug_otf,
        model/spectral.py), the input's Fourier amplitude mixed within the batch (preprocessing.aug_fourier) and the
        targets denoised (preprocessing.target_denoise)."""
        x01 = x01.to(self.device, non_blocking=True)
        y01 = y01.to(self.device, non_blocking=True)
        cfg = self.cfg
        img, extra = x01[:, :1], x01[:, 1:]               # extra: segmentation_mask's channel, not augmented
        strength = float(getattr(cfg, "aug_otf", 0.0) or 0.0)
        if strength > 0 and getattr(cfg, "augment", True):
            img = otf_swap(img, strength, float(cfg.aug_p))
        if getattr(cfg, "aug_fourier", 0) and cfg.augment:
            img = fourier_mix(img, float(cfg.aug_fourier), float(cfg.aug_fourier_beta), float(cfg.aug_p))
        x01 = img if extra.shape[1] == 0 else torch.cat([img, extra], 1)
        x01 = wavelet.augment_input(x01, cfg)             # wavelet features of augmented input
        if self.target_denoiser is not None:
            y01 = self.target_denoiser(y01, mask)
        A = to_net(x01)
        B = to_net(y01)
        full = mask is None or bool(mask.all())
        if self.n_out == 1 and not full:
            raise ValueError("one organelle: every patch needs its target")
        return A, B, full

    # ---- metadata
    def _cond_batch(self, n, meta=None):
        """The generator's metadata input for n patches: meta (n, dim) as given, else the image's (using_meta),
        else every value unknown; None without model.meta_features."""
        if self.meta is None:
            return None
        if meta is not None:
            meta = torch.as_tensor(meta, dtype=torch.float32).to(self.device)
            return meta[None].expand(n, -1) if meta.ndim == 1 else meta
        vec = self._cond.to(self.device) if self._cond is not None else self._missing
        return vec[None].expand(n, -1)

    @contextlib.contextmanager
    def using_meta(self, raw):
        """Predictions inside are of an input with these metadata ({feature: raw value}, e.g. metadata.raw_of
        of a sample): what model.meta_features conditions on. Does nothing without it."""
        before = self._cond
        self._cond = None if self.meta is None else torch.from_numpy(self.meta.encode(raw or {}))
        try:
            yield
        finally:
            self._cond = before

    def _train_cond(self, meta, n):
        """Training: the batch's metadata on the device, each value replaced by 'unknown' with probability
        model.meta_drop (so the model learns to do without, as for a new microscope)."""
        if self.meta is None:
            return None
        cond = self._missing[None].expand(n, -1) if meta is None else meta.to(self.device, torch.float32)
        p = float(self.cfg.meta_drop)
        if p > 0:
            drop = torch.rand(n, len(self.meta.features), device=self.device) < p
            cond = torch.where(drop[:, self._owner], self._missing[None], cond)
        return cond

    def _generate(self, A, cond=None):
        return self.G(A) if cond is None else self.G(A, cond)

    def _seg_term(self, B, full, mask):
        """model.seg_head: (loss_seg x (BCE + Dice) of the masks of the last _generate against the targets' Otsu
        masks, {logged values}); (None, {}) without the head."""
        if not getattr(self.cfg, "seg_head", False):
            return None, {}
        from model import seghead
        head = seghead.find(self.G)
        loss, parts = seghead.seg_loss(head.mask, B, None if full else mask)
        return float(self.cfg.loss_seg) * loss, parts

    # ---- training on DataLoader batches
    def train_batch(self, batch):
        """One step on a DataLoader batch of TrainPatches (or tile store) items: (x, y, mask[, meta]), x and y with
        a dimension of patches per image, meta (model.meta_features) one vector per image."""
        if isinstance(batch, dict) and "variance" in batch:   # preprocessing.target_variance: the L1's weights
            x, y, m = batch["x"], batch["y"], batch["mask"]
            k = x.shape[1]
            meta = batch.get("meta")
            cond = self._train_cond(meta.repeat_interleave(k, 0) if meta is not None else None, len(x) * k)
            weights = 1 + self.cfg.variance_alpha * batch["variance"].flatten(0, 1)
            return self.train_step(x.flatten(0, 1), y.flatten(0, 1), m.repeat_interleave(k, 0), cond,
                                   pixel_weights=weights)
        x, y, m, *rest = batch
        k = x.shape[1]
        cond = self._train_cond(rest[0].repeat_interleave(k, 0) if rest else None, len(x) * k)
        return self.train_step(x.flatten(0, 1), y.flatten(0, 1), m.repeat_interleave(k, 0), cond)

    # ---- prediction
    def inference_generator(self):
        """The generator to predict with: the equivariant one exported to plain PyTorch (model.eq_export), kept
        until its weights change (an optimiser step or a load bumps their version), else the generator itself."""
        self.G.eval()
        if not (self.cfg.eq_export and self._has_escnn()):
            return self.G
        version = tuple(p._version for p in self.G.parameters())
        if self._exported is None or self._exported[0] != version:
            self._exported = (version, self.G.export().to(self.device).eval())
        return self._exported[1]

    def _has_escnn(self):
        key = id(self.G)                                  # refocusing replaces G after this class built it
        if getattr(self, "_escnn_of", (None,))[0] != key:
            self._escnn_of = (key, has_escnn(self.G))
        return self._escnn_of[1]

    @torch.no_grad()
    def predict(self, x01, batch=16, meta=None):
        """Generator output (N, C, P, P) in [0, 1] for patches (N, 1, P, P) in [0, 1] (eval mode: no dropout);
        C = one channel per organelle. meta (N, dim): each patch's encoded metadata (model.meta_features; default:
        the image's of using_meta)."""
        G = self.inference_generator()
        out = []
        for i in range(0, len(x01), batch):
            xb = x01[i:i + batch].to(self.device)
            xb = wavelet.augment_input(xb, self.cfg)     # same input features as during training
            cond = self._cond_batch(len(xb), None if meta is None else meta[i:i + batch])
            with self._autocast():
                y = G(to_net(xb)) if cond is None else G(to_net(xb), cond)
            if not y.isfinite().all():
                raise FloatingPointError("nonfinite generator output")
            out.append(from_net(y).float().clamp(0, 1).cpu())
        return torch.cat(out)

    # ---- checkpoints
    def _sched_state(self):
        return [s.state_dict() for s in self.sched]

    def _load_sched(self, states):
        for s, sd in zip(self.sched, states):
            s.load_state_dict(sd)
            if isinstance(s, torch.optim.lr_scheduler.LambdaLR):
                # the saved lr follows the old schedule; apply the current one (e.g. a longer epochs_decay on resume)
                s.lr_lambdas = [self._rule() for _ in s.optimizer.param_groups]
                for group, base, rule in zip(s.optimizer.param_groups, s.base_lrs, s.lr_lambdas):
                    group["lr"] = base * rule(s.last_epoch)


class Ensemble:
    """Several trained models as one (e.g. the K fold models of a cross-validation): the mean of their predictions.
    Refocusing models are told each input's modality and pixel size (using_input) all together."""

    def __init__(self, models):
        self.models = list(models)
        if all(hasattr(m, "using_input") for m in self.models):
            self.using_input = self._using_input

    @property
    def device(self):
        return self.models[0].device

    @contextlib.contextmanager
    def _using_input(self, modality=None, pixel_size=None):
        with contextlib.ExitStack() as stack:
            for m in self.models:
                stack.enter_context(m.using_input(modality, pixel_size))
            yield

    @contextlib.contextmanager
    def using_meta(self, raw):
        """Each model encodes the metadata its own way (each fold fitted its encoder on its own training set)."""
        with contextlib.ExitStack() as stack:
            for m in self.models:
                if hasattr(m, "using_meta"):
                    stack.enter_context(m.using_meta(raw))
            yield

    def predict(self, x01, batch=16):
        return sum(m.predict(x01, batch) for m in self.models) / len(self.models)
