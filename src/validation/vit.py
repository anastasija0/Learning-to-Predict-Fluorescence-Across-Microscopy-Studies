"""A plain Vision Transformer encoder (ViT, Dosovitskiy et al. 2021) that loads pretrained checkpoints of the common
layouts, for the feature-space metrics of features.py (STED-FM's ViT-S, Bilodeau et al., Nature Methods 2026, or any
other ViT). No timm needed.

Layouts it reads:
    timm / MAE (He et al. 2022)   patch_embed.proj, cls_token, pos_embed, blocks.<i>.{norm1, attn.qkv, attn.proj,
                                  norm2, mlp.fc1, mlp.fc2[, ls1, ls2]}, norm (or fc_norm)
    torchvision                   conv_proj, class_token, encoder.pos_embedding, encoder.layers.encoder_layer_<i>.
                                  {ln_1, self_attention.in_proj_*, self_attention.out_proj, ln_2, mlp.0 / linear_1,
                                  mlp.3 / linear_2}, encoder.ln
Whatever comes before those names (module., model., backbone., backbone.vit., encoder., teacher., a Lightning
checkpoint's state_dict, ...) is found and stripped; what isn't the encoder (an MAE's decoder_* and mask_token, a
classification head, a projection head) is left out and listed. The architecture is read from the weights' shapes
(patch size, width, depth, MLP width, input channels, pretraining grid); the number of heads isn't in them: 64
dimensions per head (ViT-Ti 192/3, ViT-S 384/6, ViT-B 768/12, ViT-L 1024/16) unless given.

Checkpoints are read with torch.load(weights_only=True): tensors and plain containers only, no code runs. A .zip
archive with a checkpoint inside (as STED-FM's weights are downloaded) is read without unpacking it. A checkpoint that
needs more (pickled objects in a Lightning checkpoint's hyper-parameters) is refused; convert it once, from a source
you trust, with
    python -m validation.vit --convert downloaded.zip stedfm_vits.pth [--trust]
which keeps the encoder's weights alone. `python -m validation.vit --check stedfm_vits.pth` prints what was read.

Presets: STED-FM's four ViT-S/16 masked autoencoders (Bilodeau et al., Nature Methods 2026), the same network and
recipe each pretrained on one dataset of single-channel images in [0, 1]. A weights setting of `jump`, `hpa`, `sted`
or `sim` is downloaded once into LMC_MODELS_DIR (default data/models), resumed where the connection drops and checked
against its size and MD5:
    jump   JUMP Cell Painting (cpg0016): high-throughput images of U2OS cells, each channel its own image: DNA
           (Hoechst), ER, RNA, AGP (actin, Golgi, plasma membrane) and Mito (MitoTracker): three of our four organelles
    hpa    the Human Protein Atlas: confocal immunofluorescence of cell lines, a protein of interest next to nucleus
           and microtubule reference stains
    sted   about a million STED super-resolution images (STED-FM itself)
    sim    structured-illumination (SIM) images
`python -m validation.vit --check jump` downloads and checks one.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import io
import math
import os
import re
import time
import urllib.request
import zipfile
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ANCHORS = ("patch_embed.proj.weight", "conv_proj.weight")    # the first layer, in timm's and torchvision's names
STATE_KEYS = ("state_dict", "model", "model_state_dict", "module", "teacher", "student", "backbone", "encoder",
              "net", "network", "weights", "params")
HEAD_DIM = 64
UNSUPPORTED = ("norm_pre.", "reg_token")                     # CLIP's pre-norm, DINOv2's register tokens
STEDFM_URL = "https://s3.valeria.science/flclab-foundation-models/models/"     # MAE_SMALL_* of stedfm/models/lightly_mae.py
PRESETS = {                                                  # name: (file, bytes, MD5), as the server lists them
    "jump": ("mae-small-jump.zip", 275925928, "dbc20f3c8e76a6bbe44477c9ff20fb3a"),
    "hpa": ("mae-small-hpa.zip", 275532668, "0dbecb537a1d5edfe92abb3cf803185c"),
    "sted": ("mae-small-sted.zip", 275777796, "488cc5d1ff09ab561c69233ecaabd97c"),
    "sim": ("mae-small-sim.zip", 274921001, "b25e95b7265bd4e37bb82c407d3038d5"),
}


# ============================================================================ the network
class Attention(nn.Module):
    def __init__(self, dim, heads, qkv_bias=True):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(b, n, d))


class Mlp(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class LayerScale(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return x * self.gamma


class Block(nn.Module):
    def __init__(self, dim, heads, hidden, qkv_bias=True, layer_scale=False, eps=1e-6):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=eps)
        self.attn = Attention(dim, heads, qkv_bias)
        self.ls1 = LayerScale(dim) if layer_scale else nn.Identity()
        self.norm2 = nn.LayerNorm(dim, eps=eps)
        self.mlp = Mlp(dim, hidden)
        self.ls2 = LayerScale(dim) if layer_scale else nn.Identity()

    def forward(self, x):
        x = x + self.ls1(self.attn(self.norm1(x)))
        return x + self.ls2(self.mlp(self.norm2(x)))


class PatchEmbed(nn.Module):
    def __init__(self, patch, in_chans, dim):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, dim, patch, patch)


class ViT(nn.Module):
    """The encoder: patch embedding, class token (optional), learned or fixed position embedding at a grid of
    `grid` x `grid` patches (interpolated for other sizes), `depth` pre-norm blocks, final norm (`norm` on every token,
    or `fc_norm` on the pooled embedding, as timm's global-pool models have it)."""

    def __init__(self, patch=16, in_chans=1, dim=384, depth=12, heads=6, hidden=1536, grid=14, cls=True,
                 cls_pos=True, qkv_bias=True, layer_scale=False, final_norm="norm"):
        super().__init__()
        self.arch = dict(patch=patch, in_chans=in_chans, dim=dim, depth=depth, heads=heads, hidden=hidden, grid=grid,
                         cls=cls, cls_pos=cls_pos, qkv_bias=qkv_bias, layer_scale=layer_scale, final_norm=final_norm)
        self.patch, self.in_chans, self.dim, self.grid = patch, in_chans, dim, grid
        self.patch_embed = PatchEmbed(patch, in_chans, dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim)) if cls else None
        self.pos_embed = nn.Parameter(torch.zeros(1, grid * grid + (1 if cls and cls_pos else 0), dim))
        self.cls_pos = cls and cls_pos
        self.blocks = nn.ModuleList(Block(dim, heads, hidden, qkv_bias, layer_scale) for _ in range(depth))
        self.norm = nn.LayerNorm(dim, eps=1e-6) if final_norm == "norm" else nn.Identity()
        self.fc_norm = nn.LayerNorm(dim, eps=1e-6) if final_norm == "fc_norm" else None
        self._pos_cache = {}

    def describe(self):
        a = self.arch
        return (f"ViT: patch {a['patch']}, width {a['dim']}, depth {a['depth']}, {a['heads']} heads, MLP {a['hidden']}, "
                f"{a['in_chans']} input channel{'s' if a['in_chans'] > 1 else ''}, pretrained at "
                f"{a['grid'] * a['patch']} px, {'class token, ' if a['cls'] else ''}final {a['final_norm']}, "
                f"{sum(p.numel() for p in self.parameters()) / 1e6:.1f}M parameters")

    def _pos(self, h, w):
        """(position embedding of the class token or None, of the h x w patches (1, h*w, D)), interpolated
        (bicubic, as timm and MAE do) from the pretraining grid; cached per size until the weights change."""
        key = (h, w, self.pos_embed._version, self.pos_embed.device, self.pos_embed.dtype)
        if key not in self._pos_cache:
            pos = self.pos_embed
            cls_pos, grid_pos = (pos[:, :1], pos[:, 1:]) if self.cls_pos else (None, pos)
            if (h, w) != (self.grid, self.grid):
                g = grid_pos.reshape(1, self.grid, self.grid, -1).permute(0, 3, 1, 2)
                g = F.interpolate(g.float(), size=(h, w), mode="bicubic", align_corners=False).to(pos.dtype)
                grid_pos = g.permute(0, 2, 3, 1).reshape(1, h * w, -1)
            self._pos_cache = {key: (cls_pos, grid_pos)}         # one size at a time: the crops' size
        return self._pos_cache[key]

    def forward(self, x):
        """(class token (B, D) or None, patch tokens (B, h, w, D)) after the last block and the final norm; x
        (B, in_chans, H, W) with H, W multiples of the patch size."""
        b, _, H, W = x.shape
        h, w = H // self.patch, W // self.patch
        t = self.patch_embed.proj(x).flatten(2).transpose(1, 2)            # (B, h*w, D)
        cls_pos, pos = self._pos(h, w)
        t = t + pos
        n0 = 0
        if self.cls_token is not None:
            c = self.cls_token.expand(b, -1, -1)
            t = torch.cat([c + cls_pos if cls_pos is not None else c, t], 1)
            n0 = 1
        for blk in self.blocks:
            t = blk(t)
        t = self.norm(t)
        return (t[:, 0] if n0 else None), t[:, n0:].reshape(b, h, w, -1)

    def pool(self, cls, tokens, how="mean"):
        """One embedding per image (B, D): the mean of the patch tokens (what MAE's fine-tuning uses), or the class
        token; then fc_norm where the checkpoint has one."""
        if how == "cls":
            if cls is None:
                raise ValueError("this encoder has no class token: use fm_pool mean")
            e = cls
        else:
            e = tokens.flatten(1, 2).mean(1)
        return self.fc_norm(e) if self.fc_norm is not None else e


def random_vit(seed=0, in_chans=1):
    """A ViT-S/16 (224 px) initialised at random as timm does (truncated normal 0.02), with a fixed seed: the
    control that tells what the pretraining adds to a feature-space metric."""
    gen = torch.Generator().manual_seed(seed)
    m = ViT(16, in_chans, 384, 12, 6, 1536, 14)
    with torch.no_grad():
        for name, p in m.named_parameters():
            if "norm" in name:
                continue                                       # LayerNorm: ones / zeros as built
            if name.endswith(".bias"):
                p.zero_()
            else:
                p.copy_(torch.randn(p.shape, generator=gen).mul_(0.02).clamp_(-0.04, 0.04))
    return m


# ============================================================================ presets
def models_dir():
    from catalog import settings
    return settings.path("LMC_MODELS_DIR", "data/models")


def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def fetch(name, folder=None, log=print, tries=40):
    """The local file of preset `name` (PRESETS), downloaded into `folder` (LMC_MODELS_DIR) the first time: resumed
    where the connection drops, checked against its size and MD5 before it takes its name."""
    file, size, md5 = PRESETS[name]
    dest = Path(folder or models_dir()) / file
    if dest.is_file() and dest.stat().st_size == size:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(f"{file}.{os.getpid()}.part")         # one per process: folds started together don't mix
    url = STEDFM_URL + file
    log(f"downloading the {name} encoder: {url} ({size / 1e6:.0f} MB) -> {dest}")
    for attempt in range(tries):
        have = part.stat().st_size if part.exists() else 0
        if have >= size:
            break
        try:
            request = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
            with urllib.request.urlopen(request, timeout=60) as r, open(part, "ab" if r.status == 206 else "wb") as f:
                done, mark = (have if r.status == 206 else 0), 0
                while chunk := r.read(1 << 20):
                    f.write(chunk)
                    done += len(chunk)
                    if done * 10 // size > mark:
                        mark = done * 10 // size
                        log(f"  {done / 1e6:.0f} / {size / 1e6:.0f} MB")
        except (OSError, http.client.HTTPException) as e:          # URLError, timeouts and resets are OSErrors
            log(f"  {type(e).__name__}: {e}; resuming")
            time.sleep(min(30, 2 ** attempt))
    got = part.stat().st_size if part.exists() else 0
    if got != size or md5_of(part) != md5:
        part.unlink(missing_ok=True)
        raise SystemExit(f"{url}: {'got ' + str(got) + ' of ' + str(size) + ' bytes' if got != size else 'MD5 differs'}"
                         f"; download it by hand into {dest.parent} (src/validation/README.md)")
    os.replace(part, dest)
    return dest


def weights_file(spec, log=print):
    """The checkpoint file of a weights setting: a preset's (downloaded if needed), or the path itself."""
    return fetch(spec, log=log) if spec in PRESETS else Path(spec)


# ============================================================================ checkpoints
def checkpoint_in_zip(path):
    """The name of the checkpoint inside a downloaded .zip archive (as STED-FM's weights come), or None when `path`
    is no such archive (a checkpoint saved by torch is itself a zip, with a data.pkl inside)."""
    if not zipfile.is_zipfile(path):
        return None
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
    if any(n.endswith("data.pkl") for n in names):
        return None
    found = sorted(n for n in names if n.endswith((".pth", ".pt", ".ckpt")) and not n.startswith("__MACOSX"))
    if not found:
        raise SystemExit(f"{path}: a zip archive without a .pth / .pt / .ckpt inside")
    return found[0]


def read_checkpoint(path, trust=False):
    """What torch.load gives for a checkpoint file, or for the checkpoint inside a downloaded .zip (weights_only
    unless trust)."""
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"encoder weights {path}: no such file")
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file
        return load_file(str(path))
    source = path
    inner = checkpoint_in_zip(path)
    if inner is not None:
        with zipfile.ZipFile(path) as z:
            source = io.BytesIO(z.read(inner))
    try:
        return torch.load(source, map_location="cpu", weights_only=not trust)
    except Exception as e:
        if trust:
            raise
        raise SystemExit(f"{path}: can't be read as plain weights ({type(e).__name__}: {str(e).splitlines()[0]}). If it "
                         f"comes from a source you trust, convert it once: python -m validation.vit --convert {path} "
                         f"<out>.pth --trust") from None


def find_state(obj, depth=0):
    """The state dict (name -> tensor) inside a loaded checkpoint: the object itself, or under one of its keys."""
    if isinstance(obj, nn.Module):
        return obj.state_dict()
    if not isinstance(obj, dict) or depth > 4:
        return None
    tensors = {k: v for k, v in obj.items() if torch.is_tensor(v)}
    if any(k.endswith(ANCHORS) for k in tensors):
        return tensors
    for k in (*STATE_KEYS, *[k for k in obj if k not in STATE_KEYS]):
        if k in obj:
            found = find_state(obj[k], depth + 1)
            if found:
                return found
    return None


def encoder_prefix(keys):
    """The prefix before the encoder's names (e.g. 'backbone.vit.'): of the first layer's key; with several (DINO's
    student and teacher), the teacher's, else the shortest."""
    found = [(k[:-len(a)], a) for k in keys for a in ANCHORS if k.endswith(a)]
    if not found:
        raise SystemExit("no ViT encoder in these weights: no key ending in " + " or ".join(ANCHORS))
    teacher = [f for f in found if "teacher" in f[0]]
    return min(teacher or found, key=lambda f: len(f[0]))


TORCHVISION = [
    (r"^conv_proj\.", "patch_embed.proj."),
    (r"^class_token$", "cls_token"),
    (r"^encoder\.pos_embedding$", "pos_embed"),
    (r"^encoder\.ln\.", "norm."),
    (r"^encoder\.layers\.encoder_layer_(\d+)\.ln_1\.", r"blocks.\1.norm1."),
    (r"^encoder\.layers\.encoder_layer_(\d+)\.ln_2\.", r"blocks.\1.norm2."),
    (r"^encoder\.layers\.encoder_layer_(\d+)\.self_attention\.in_proj_weight$", r"blocks.\1.attn.qkv.weight"),
    (r"^encoder\.layers\.encoder_layer_(\d+)\.self_attention\.in_proj_bias$", r"blocks.\1.attn.qkv.bias"),
    (r"^encoder\.layers\.encoder_layer_(\d+)\.self_attention\.out_proj\.", r"blocks.\1.attn.proj."),
    (r"^encoder\.layers\.encoder_layer_(\d+)\.mlp\.(0|linear_1)\.", r"blocks.\1.mlp.fc1."),
    (r"^encoder\.layers\.encoder_layer_(\d+)\.mlp\.(3|linear_2)\.", r"blocks.\1.mlp.fc2."),
]


def timm_names(state):
    """(the encoder's weights under timm's names, the keys left out). torchvision's names are translated (its
    attention's in_proj is q, k, v stacked as timm's qkv)."""
    prefix, anchor = encoder_prefix(state)
    mine = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
    others = sorted(k for k in state if not k.startswith(prefix))
    if anchor == "conv_proj.weight":
        out = {}
        for k, v in mine.items():
            for pat, rep in TORCHVISION:
                if re.match(pat, k):
                    out[re.sub(pat, rep, k)] = v
                    break
            else:
                others.append(prefix + k)                          # heads, ...
        mine = out
    return mine, others


def is_square(n):
    r = int(round(math.sqrt(n)))
    return r * r == n


def arch_of(state, heads=None):
    """The ViT's constructor arguments, from the shapes of its weights (timm names)."""
    w = state["patch_embed.proj.weight"]
    dim, in_chans, patch = w.shape[0], w.shape[1], w.shape[-1]
    depth = len({int(m.group(1)) for k in state for m in [re.match(r"blocks\.(\d+)\.", k)] if m})
    if not depth:
        raise SystemExit("no transformer blocks (blocks.<i>.*) in these weights")
    if "blocks.0.attn.qkv.weight" not in state:
        raise SystemExit("blocks without a fused qkv projection (e.g. BEiT's q_bias / v_bias): not supported")
    other = sorted(k for k in state if k.startswith(UNSUPPORTED) or re.match(r"blocks\.\d+\.attn\.[qk]_norm\.", k))
    if other:
        raise SystemExit(f"layers this ViT doesn't have: {other[:4]} (pre-norm, register tokens, q/k norm): not "
                         "supported")
    cls = "cls_token" in state
    L = state["pos_embed"].shape[1] if "pos_embed" in state else None
    if L is None:
        raise SystemExit("no position embedding (pos_embed) in these weights")
    if cls and is_square(L - 1):
        grid, cls_pos = int(math.isqrt(L - 1)), True
    elif is_square(L):
        grid, cls_pos = int(math.isqrt(L)), False
    else:
        raise SystemExit(f"position embedding of {L} tokens: not a square grid (+ a class token); register tokens "
                         "aren't supported")
    final = "norm" if "norm.weight" in state else "fc_norm" if "fc_norm.weight" in state else "none"
    return dict(patch=patch, in_chans=in_chans, dim=dim, depth=depth, heads=heads or max(1, dim // HEAD_DIM),
                hidden=state["blocks.0.mlp.fc1.weight"].shape[0], grid=grid, cls=cls, cls_pos=cls_pos,
                qkv_bias="blocks.0.attn.qkv.bias" in state, layer_scale="blocks.0.ls1.gamma" in state,
                final_norm=final)


def load_vit(spec, heads=None, trust=False, log=print):
    """(ViT in eval mode, its weights frozen, {what was read}) of `spec`: a checkpoint file, a preset (PRESETS:
    downloaded the first time), or 'random' / 'random:<seed>' (the randomly initialised ViT-S control)."""
    spec = str(spec)
    if spec == "random" or spec.startswith("random:"):
        seed = int(spec.split(":", 1)[1]) if ":" in spec else 0
        m = random_vit(seed)
        info = {"weights": spec, "ignored": [], "arch": m.arch}
    else:
        path = weights_file(spec, log)
        state, ignored = timm_names(find_state(read_checkpoint(path, trust)) or {})
        arch = arch_of(state, heads)
        m = ViT(**arch)
        own = m.state_dict()
        missing = [k for k in own if k not in state]
        if missing:
            raise SystemExit(f"{spec}: the encoder's weights lack {missing[:6]}{' ...' if len(missing) > 6 else ''}")
        bad = [k for k in own if state[k].shape != own[k].shape]
        if bad:
            raise SystemExit(f"{spec}: shapes differ for {bad[:6]}")
        m.load_state_dict({k: state[k] for k in own})
        ignored += [k for k in state if k not in own]
        info = {"weights": spec, "file": str(path), "ignored": ignored, "arch": arch}
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m, info


def ignored_summary(keys):
    """'decoder_* (16), head.* (2)': the left-out keys grouped by their first name."""
    groups = {}
    for k in keys:
        groups.setdefault(re.split(r"[._]", k.split(".")[0] if "." in k else k)[0], []).append(k)
    return ", ".join(f"{g}* ({len(v)})" for g, v in sorted(groups.items())) or "nothing"


# ============================================================================ command
def main():
    parser = argparse.ArgumentParser(description="Check or convert the weights of a pretrained ViT encoder (see the "
                                                 "module docstring).")
    presets = " | ".join(PRESETS)
    parser.add_argument("--check", metavar="WEIGHTS", help=f"read a checkpoint ({presets}: downloaded first): the "
                                                           "architecture, what was left out, a test forward")
    parser.add_argument("--convert", nargs=2, metavar=("IN", "OUT"), help="keep the encoder's weights alone (timm "
                                                                          "names) in a plain .pth")
    parser.add_argument("--trust", action="store_true", help="--convert: unpickle the whole file (only for files from "
                                                             "a source you trust: unpickling can run code)")
    parser.add_argument("--heads", type=int, default=None, help="attention heads (default: width / 64)")
    args = parser.parse_args()
    if args.convert:
        src, dst = args.convert
        state, ignored = timm_names(find_state(read_checkpoint(weights_file(src), args.trust)) or {})
        own = ViT(**arch_of(state, args.heads)).state_dict()      # fails here if it isn't a ViT we can build
        ignored += [k for k in state if k not in own]
        torch.save({k: state[k] for k in own if k in state}, dst)
        print(f"{dst}: {len(own)} tensors of the encoder; left out: {ignored_summary(ignored)}")
        return
    if not args.check:
        parser.error("give --check WEIGHTS or --convert IN OUT")
    m, info = load_vit(args.check, args.heads)
    print(f"{info.get('file', args.check)}\n  {m.describe()}\n  left out: {ignored_summary(info['ignored'])}")
    size = m.grid * m.patch
    with torch.no_grad():
        cls, tok = m(torch.rand(2, m.in_chans, size, size))
        e = m.pool(cls, tok)
    print(f"  test forward on 2 x {size} px: tokens {tuple(tok.shape)}, pooled {tuple(e.shape)}, finite "
          f"{bool(torch.isfinite(e).all())}")


if __name__ == "__main__":
    main()
