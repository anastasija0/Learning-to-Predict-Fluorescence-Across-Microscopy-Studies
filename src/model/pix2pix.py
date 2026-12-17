"""pix2pix (Isola et al., 2017): trains the networks of networks.py with GAN + reconstruction loss.

  - loss: GAN loss + lambda_l1 * reconstruction loss (losses.py; L1 alone by default, as the paper). Adam
    (lr 2e-4, betas 0.5 / 0.999), constant lr then linear decay to 0; other optimisers / policies in base.py.
  - several organelles (cfg.organelles): the generator has one output channel per organelle. Most fields of view
    have only some targets, so a mask (N, C) says which channels are real: the reconstruction loss is the mean over
    the real channels only, and the discriminator judges each real (input, organelle) pair on its own, told which
    organelle by C extra one-hot input channels. A missing target contributes nothing. With one organelle this is
    plain pix2pix, as before (and older checkpoints load).
  - model.equivariant: the networks of equivariant.py instead (D4-equivariant generator, invariant discriminator),
    with the same losses, masking and training step; predictions use the generator exported to plain PyTorch
    (model.eq_export). Off, the networks are exactly those of networks.py. (Built in base.py.)
  - refocus.enabled: model/refocus.py (RefocusPix2Pix); model.build picks the class.
Images are in [0, 1] outside this module and [-1, 1] inside the networks. Whole images are predicted tile by
tile in validation/stitching.py.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from model.base import ImageModel, from_net, load_module, to_net, unet_depth  # noqa: F401  (re-exported)
from model.networks import GANLoss


def build_model(cfg, device, log=None):
    """The model of a config (model.build: RefocusPix2Pix, UNet or Pix2Pix); kept for older imports."""
    import model
    return model.build(cfg, device, log)


class Pix2Pix(ImageModel):
    """Both networks, their optimisers and lr schedules, and one training step."""

    name = "pix2pix"
    uses_discriminator = True

    def __init__(self, cfg, device, log=None, *, inference_only=False):
        super().__init__(cfg, device, log, inference_only=inference_only)
        if inference_only:
            return
        self.opt_G = self._optimizer(self.G.parameters(), cfg.lr)
        self.opt_D = self._optimizer(self.D.parameters(), cfg.lr_d or cfg.lr)
        self.sched = [self._scheduler(o) for o in (self.opt_G, self.opt_D)]
        self.gan = GANLoss(cfg.gan_mode).to(device)

    def describe(self):
        n_d = sum(p.numel() for p in self.D.parameters()) / 1e6
        kind = "invariant PatchGAN" if self.equivariant else "PatchGAN"
        return f"{kind} {self.cfg.d_layers} layers ({n_d:.1f}M), GAN {self.cfg.gan_mode} + {self.cfg.lambda_l1:g} x"

    def _judged(self, A, Y, present):
        """What D sees: the input with each real channel of Y (with which organelle it is, for several)."""
        if present is None:
            return torch.cat([A, Y], 1)
        n, c = present
        P = A.shape[-1]
        which = F.one_hot(c, self.n_out).to(A.dtype)[:, :, None, None].expand(-1, -1, P, P)
        return torch.cat([A[n], Y[n, c][:, None], which], 1)

    def _present(self, B, full, mask):
        """(patch, channel) indices of the real targets, for several organelles (None: one organelle)."""
        if self.n_out == 1:
            return None
        real = torch.ones(B.shape[:2], dtype=torch.bool, device=self.device) if full else mask.to(self.device).bool()
        return real.nonzero(as_tuple=True)

    def adversarial_step(self, A, B, fake, full, mask, extra_G=None, pixel_weights=None):
        """The pix2pix update for generated images `fake` of inputs A against targets B: D on real and generated
        pairs, then G on fooling D plus lambda_l1 * the reconstruction loss (plus extra_G, e.g. refocusing's
        losses). Returns the logged losses."""
        present = self._present(B, full, mask)

        # ---- D: real pairs -> 1, generated pairs -> 0
        for p in self.D.parameters():
            p.requires_grad_(True)
        self.opt_D.zero_grad(set_to_none=True)
        with self._autocast():
            pred_fake = self.D(self._judged(A, fake.detach(), present))
            pred_real = self.D(self._judged(A, B, present))
            loss_D = 0.5 * (self.gan(pred_fake, False) + self.gan(pred_real, True))
        self.scaler.scale(loss_D).backward()
        self.scaler.step(self.opt_D)

        # ---- G: fool D, and stay close to the target (reconstruction loss, real channels only)
        for p in self.D.parameters():
            p.requires_grad_(False)
        self.opt_G.zero_grad(set_to_none=True)
        with self._autocast():
            pred = self.D(self._judged(A, fake, present))
            loss_G_gan = self.gan(pred, True)
        rec, parts = self.rec(fake, B, None if full else mask, pixel_weights)
        loss_G_l1 = rec * self.cfg.lambda_l1
        loss_G = loss_G_gan + loss_G_l1 + (extra_G if extra_G is not None else 0)
        self.scaler.scale(loss_G).backward()
        self.scaler.step(self.opt_G)
        self.scaler.update()

        with torch.no_grad():
            d_real = torch.sigmoid(pred_real.float()).mean() if self.cfg.gan_mode == "vanilla" else pred_real.mean()
            d_fake = torch.sigmoid(pred_fake.float()).mean() if self.cfg.gan_mode == "vanilla" else pred_fake.mean()
        return {"loss_D": loss_D.item(), "loss_G_GAN": loss_G_gan.item(), "loss_G_L1": loss_G_l1.item(),
                "loss_rec": rec.item(), "D_real": d_real.item(), "D_fake": d_fake.item(),
                **({f"rec_{t}": v.item() for t, v in parts.items()} if len(parts) > 1 else {})}

    def train_step(self, x01, y01, mask=None, cond=None, pixel_weights=None):
        """One step on patches x01 (N, 1, P, P), y01 (N, C, P, P); mask (N, C): which target channels are real
        (None = all); cond (N, dim): the patches' encoded metadata (model.meta_features)."""
        A, B, full = self._targets(x01, y01, mask)
        self.G.train(); self.D.train()
        with self._autocast():
            fake = self._generate(A, cond)
        seg, seg_parts = self._seg_term(B, full, mask)      # model.seg_head: inside lambda_l1, as the reconstruction
        out = self.adversarial_step(A, B, fake, full, mask, None if seg is None else seg * self.cfg.lambda_l1,
                                    pixel_weights=pixel_weights)
        return {**out, **{k: v.item() for k, v in seg_parts.items()}}

    # ---- checkpoints
    def state_dict(self):
        return {"G": self.G.state_dict(), "D": self.D.state_dict(),
                "opt_G": self.opt_G.state_dict(), "opt_D": self.opt_D.state_dict(),
                "sched": self._sched_state(), "scaler": self.scaler.state_dict()}

    def load_state_dict(self, state, generator_only=False):
        load_module(self.G, state["G"])
        if generator_only:
            return
        load_module(self.D, state["D"])
        self.opt_G.load_state_dict(state["opt_G"])
        self.opt_D.load_state_dict(state["opt_D"])
        self._load_sched(state["sched"])
        self.scaler.load_state_dict(state["scaler"])
