"""LPIPS (Zhang et al. 2018, sec. 3 and eq. 1): the perceptual term of the VQGAN's loss (vqgan.py, vq.lpips).

The features of the conv1_2, conv2_2, conv3_3, conv4_3 and conv5_3 layers of an ImageNet VGG16 (after their ReLU)
of both images are unit-normalised in the channel dimension, their squared difference scaled channel-wise by the
learned weights w_l ("lin", v0.1), averaged over the positions and summed over the layers. Images in [-1, 1] go in
through LPIPS's scaling layer; our one-channel fluorescence images are repeated to the three channels VGG takes.
The network is frozen: no gradient reaches it, it stays in eval mode, and it isn't part of a checkpoint.
Keep its natural-image bias in mind (paper card in docs/papers/losses/).

Weights, downloaded on first use into <cache>/hub/checkpoints:
    VGG16      torchvision's IMAGENET1K_V1 (vgg16-397923af.pth, 528 MB)
    lin v0.1   the `lpips` package's file if it is installed, else from github.com/richzhang/PerceptualSimilarity
<cache> is LMC_TORCH_HOME (a machine setting, catalog/settings.py: .env or the environment) unless TORCH_HOME is
set, else torch's default (~/.cache/torch). On the RCP server .env has LMC_TORCH_HOME="${LMC_VOLUME}/gduric/
torch_home", which holds both files; pods, whose job script rewrites the LMC_ paths to /scratch, read them from
/scratch/gduric/torch_home without internet. Elsewhere, fill a cache once on a machine with internet:
    python -m model.perceptual
"""
from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

LIN_URL = "https://github.com/richzhang/PerceptualSimilarity/raw/master/lpips/weights/v0.1/vgg.pth"
LIN_FILE = "lpips_vgg_v0.1.pth"
SLICES = ((0, 4), (4, 9), (9, 16), (16, 23), (23, 30))    # torchvision vgg16.features up to relu1_2 ... relu5_3
CHANNELS = (64, 128, 256, 512, 512)
SHIFT = (-0.030, -0.088, -0.188)                          # LPIPS's ScalingLayer, for inputs in [-1, 1]
SCALE = (0.458, 0.448, 0.450)


def use_cache():
    """Point torch's hub cache at LMC_TORCH_HOME/hub (unless TORCH_HOME is set); returns the cache folder."""
    from catalog import settings
    home = settings.get("LMC_TORCH_HOME")
    if home and not os.environ.get("TORCH_HOME"):
        torch.hub.set_dir(str(Path(home).expanduser() / "hub"))
    return torch.hub.get_dir()


def lin_weights():
    """The state dict of LPIPS's linear layers (lin0.model.1.weight ... lin4.model.1.weight)."""
    use_cache()
    try:
        import lpips                                      # noqa: F401  (optional: its bundled file)
        path = os.path.join(os.path.dirname(lpips.__file__), "weights", "v0.1", "vgg.pth")
        return torch.load(path, map_location="cpu", weights_only=True)
    except ImportError:
        return torch.hub.load_state_dict_from_url(LIN_URL, file_name=LIN_FILE, map_location="cpu", progress=False)


def vgg_features(pretrained=True):
    from torchvision.models import VGG16_Weights, vgg16
    if pretrained:
        use_cache()
    return vgg16(weights=VGG16_Weights.IMAGENET1K_V1 if pretrained else None).features


class LPIPS(nn.Module):
    """lpips(a, b) -> (M,) distances of image pairs (M, 3, H, W) in [-1, 1]. pretrained=False: a random VGG and
    weights of 1 (for tests: no download)."""

    def __init__(self, pretrained=True):
        super().__init__()
        features = vgg_features(pretrained)
        self.slices = nn.ModuleList(nn.Sequential(*[features[i] for i in range(a, b)]) for a, b in SLICES)
        self.lins = nn.ModuleList(nn.Conv2d(c, 1, 1, bias=False) for c in CHANNELS)
        if pretrained:
            state = lin_weights()
            for i, lin in enumerate(self.lins):
                lin.weight.data.copy_(state[f"lin{i}.model.1.weight"])
        else:
            for lin in self.lins:
                nn.init.ones_(lin.weight)
        self.register_buffer("shift", torch.tensor(SHIFT).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("scale", torch.tensor(SCALE).view(1, 3, 1, 1), persistent=False)
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def train(self, mode=True):                           # frozen: always in eval mode
        return super().train(False)

    def forward(self, a, b):
        x, y = (a - self.shift) / self.scale, (b - self.shift) / self.scale
        total = 0
        for block, lin in zip(self.slices, self.lins):
            x, y = block(x), block(y)
            fx, fy = x.float(), y.float()
            fx = fx / (fx.pow(2).sum(1, keepdim=True).sqrt() + 1e-10)
            fy = fy / (fy.pow(2).sum(1, keepdim=True).sqrt() + 1e-10)
            total = total + F.conv2d((fx - fy) ** 2, lin.weight.float()).mean((1, 2, 3))
        return total


class PerceptualLoss:
    """loss(fake, real, mask) -> mean LPIPS over the real target channels of images (N, C, P, P) in [-1, 1], each
    channel on its own (repeated to RGB); mask (N, C) as ReconstructionLoss's (None = all)."""

    def __init__(self, device, pretrained=True):
        self.net = LPIPS(pretrained).to(device)

    def __call__(self, fake, real, mask=None):
        if mask is None or bool(mask.all()):
            f, r = fake.flatten(0, 1), real.flatten(0, 1)
        else:
            n, c = mask.to(fake.device).bool().nonzero(as_tuple=True)
            f, r = fake[n, c], real[n, c]
        rgb = lambda t: t[:, None].expand(-1, 3, -1, -1)
        return self.net(rgb(f), rgb(r.to(f.dtype))).mean()


def main():
    """Download both weights into the cache (<cache>/hub/checkpoints), or check that they are there."""
    vgg_features(True)
    lin_weights()
    print(f"VGG16 and LPIPS lin weights in {use_cache()}/checkpoints")


if __name__ == "__main__":
    main()
