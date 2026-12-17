"""The models: transmitted light (BF / PC / DIC) -> one fluorescence channel per organelle.

    networks.py     U-Net generator, PatchGAN discriminator, weight init, GAN loss
    equivariant.py  the same networks D4-equivariant (escnn): model.equivariant
    losses.py       the reconstruction loss: weighted L1, L2, 1 - SSIM, 1 - Pearson, over the real targets only
    base.py         what all models share: generator (plain or equivariant), optimiser, lr schedule, prediction,
                    ensembles
    pix2pix.py      pix2pix: generator + discriminator, GAN + reconstruction loss
    unet.py         U-Net: the same generator on the reconstruction loss alone
    refocus.py      latent refocusing on top of the equivariant pix2pix: refocus.enabled
    vqgan.py        VQGAN as a translator: encoder, quantizer (quantize.py), decoder, PatchGAN; LPIPS
                    (perceptual.py), codebook and adaptive GAN losses: arch vqgan

build(cfg, device, log) gives the model of the config: RefocusPix2Pix with refocus.enabled, else that of cfg.arch.
"""


def build(cfg, device, log=None, *, inference_only=False):
    if getattr(cfg, "refocus_enabled", False):
        from model.refocus import RefocusPix2Pix
        return RefocusPix2Pix(cfg, device, log, inference_only=inference_only)
    if cfg.arch == "unet":
        from model.unet import UNet
        return UNet(cfg, device, log, inference_only=inference_only)
    if cfg.arch == "vqgan":
        from model.vqgan import VQGAN
        return VQGAN(cfg, device, log, inference_only=inference_only)
    from model.pix2pix import Pix2Pix
    return Pix2Pix(cfg, device, log, inference_only=inference_only)


LOSS_NAMES = (("ssim", "SSIM"), ("pcc", "PCC"), ("l1", "L1"), ("l2", "L2"), ("msssim", "MS-SSIM"),
              ("grad", "gradient"), ("dice", "Dice"), ("spectral", "spectral"), ("complex_fourier", "complex Fourier"))


def loss_text(cfg):
    """The reconstruction loss in words, e.g. '0.84 SSIM + 0.16 L1' or 'SSIM + PCC + L1 (foreground x3) + 0.5 Dice'."""
    fg = float(getattr(cfg, "loss_fg_weight", 0) or 0)
    terms = []
    for t, name in LOSS_NAMES:
        w = getattr(cfg, f"loss_{t}", 0)
        if not w:
            continue
        if t == "l1" and getattr(cfg, "l1_mode", "standard") == "foreground":
            name += " (foreground only)"
        name += f" (foreground x{1 + fg:g})" if fg and t in ("l1", "l2") else ""
        terms.append(f"{w:g} {name}" if w != 1 else name)
    if getattr(cfg, "seg_head", False):
        terms.append(f"{cfg.loss_seg:g} mask head (BCE + Dice)" if cfg.loss_seg != 1 else "mask head (BCE + Dice)")
    return " + ".join(terms)
