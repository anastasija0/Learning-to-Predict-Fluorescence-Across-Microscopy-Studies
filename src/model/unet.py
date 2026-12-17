"""U-Net regression: the pix2pix generator trained on the reconstruction loss alone (no discriminator).

With the same generator, settings and data, UNet vs pix2pix isolates one question: does the adversarial loss help?
(pix2pix = this + lambda_gan * GAN loss.) Regression predicts the conditional mean (L2) or median (L1) of the
target given the input: where the input is ambiguous it is blurred, but it doesn't invent structures.
Literature: Ronneberger et al. 2015 (U-Net), Ounkomol et al. 2018 (fnet: label-free prediction of organelles from
transmitted light, U-Net + MSE), Weigert et al. 2018 (CARE, U-Net + L1 / L2).
"""
from __future__ import annotations

from model.base import ImageModel, load_module


class UNet(ImageModel):
    name = "unet"

    def __init__(self, cfg, device, log=None, *, inference_only=False):
        super().__init__(cfg, device, log, inference_only=inference_only)
        if inference_only:
            return
        self.opt_G = self._optimizer(self.G.parameters(), cfg.lr)
        self.sched = [self._scheduler(self.opt_G)]

    def describe(self):
        return "no discriminator, loss"

    def train_step(self, x01, y01, mask=None, cond=None, pixel_weights=None):
        """One step on patches x01 (N, 1, P, P), y01 (N, C, P, P); mask (N, C): which target channels are real;
        cond (N, dim): the patches' encoded metadata (model.meta_features); pixel_weights (N, C, P, P): the L1's
        (preprocessing.target_variance)."""
        A, B, full = self._targets(x01, y01, mask)
        self.G.train()
        self.opt_G.zero_grad(set_to_none=True)
        with self._autocast():
            fake = self._generate(A, cond)
        loss, parts = self.rec(fake, B, None if full else mask, pixel_weights)
        seg, seg_parts = self._seg_term(B, full, mask)      # model.seg_head
        total = loss if seg is None else loss + seg
        self.scaler.scale(total).backward()
        self.scaler.step(self.opt_G)
        self.scaler.update()
        return {"loss_rec": loss.item(), **({f"rec_{t}": v.item() for t, v in parts.items()} if len(parts) > 1 else {}),
                **{k: v.item() for k, v in seg_parts.items()}}

    def state_dict(self):
        return {"G": self.G.state_dict(), "opt_G": self.opt_G.state_dict(), "sched": self._sched_state(),
                "scaler": self.scaler.state_dict()}

    def load_state_dict(self, state, generator_only=False):
        load_module(self.G, state["G"])
        if generator_only:
            return
        self.opt_G.load_state_dict(state["opt_G"])
        self._load_sched(state["sched"])
        self.scaler.load_state_dict(state["scaler"])
