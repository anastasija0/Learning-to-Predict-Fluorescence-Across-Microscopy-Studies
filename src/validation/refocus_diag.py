"""Diagnostics of the refocusing model, at every validation (refocus.enabled), on fixed patches of a few validation
stacks (preprocessing.triplets.val_stacks: the same crop at several z):

  - refocus: from each slice, the bright-field image predicted at every other slice of its stack, against the real
    one: L1 and SSIM, and the L1 of the input itself as the prediction (what refocusing must beat)
  - focus: ẑ against z where the best focus is known: mean absolute error (µm), scatter plot
  - ω: pointwise, a histogram per level and a warning when mean |ω|·4^level falls below refocus.omega_warn at a
    level that turns; spectral, ω_j(|f|) against the physics' and a warning when mean |ω| falls below
    refocus.spectral_warn of the physics' (either: the model has collapsed to plain focus invariance)
  - a panel: the real slices; the bright field refocused from the slice nearest the best focus to each of them; the
    fluorescence predicted from each slice, and the target

Plots go to <run>/refocus/epoch_XXX_{panel,focus,omega}.png; the numbers to metrics.csv (fields()).
"""
from __future__ import annotations

import math

import numpy as np
import torch

from model.pix2pix import from_net, to_net

METRICS = ["val_refocus_l1", "val_refocus_ssim", "val_refocus_l1_input", "val_focus_mae"]
TRAIN_LOSSES = ["loss_refocus_L1", "loss_refocus_SSIM", "loss_focus", "loss_cons"]


def fields(model):
    """metrics.csv columns the refocusing model adds."""
    return TRAIN_LOSSES + METRICS + [f"omega_l{level}" for level in range(len(model.G.R.fields))]


def spectral(R):
    return hasattr(R, "curves")


def threshold(R, cfg):
    return cfg.refocus_spectral_warn if spectral(R) else cfg.refocus_omega_warn


def collapsed(R, limit):
    """Levels that turn and whose strength (R.stats()) is below limit."""
    return [level for level, n, _, strength, turns in R.stats() if turns and n and strength < limit]


def _ssim(a, b):
    from torchmetrics.functional.image import structural_similarity_index_measure
    return structural_similarity_index_measure(a.float(), b.float(), data_range=1.0, reduction="none")


@torch.no_grad()
def diagnose(model, VS, cfg, out_dir=None, epoch=0, log=print):
    """The diagnostics' numbers ({metrics.csv column: value}); with out_dir, also the plots."""
    G, dev = model.G, model.device
    G.eval()
    film = G.film is not None
    l1s, ssims, l1_in, zh_all, z_all = [], [], [], [], []
    panel = None
    for gi, g in enumerate(VS["group"].unique().tolist()):
        idx = (VS["group"] == g).nonzero()[:, 0]
        idx = idx[VS["z"][idx].argsort()]
        S = len(idx)
        x01 = VS["X"][idx].to(dev)
        mod = VS["modality"][idx].to(dev) if film else None
        feats = G.encode(to_net(x01), mod)
        zh = G.focus(feats[-1])
        scale = G.scale(VS["study"][idx].to(dev), VS["z_step"][idx].to(dev).float())
        px = VS["pixel_size"][idx].to(dev).float()
        known = VS["z_known"][idx].to(dev)
        zh_all.append(zh[known].cpu())
        z_all.append((scale * torch.nan_to_num(VS["dz"][idx].to(dev).float()))[known].cpu())
        z = VS["z"][idx].to(dev).float()
        dz = VS["dz"][idx]
        a0 = int(torch.nan_to_num(dz.abs(), nan=1e9).argmin()) if bool(VS["z_known"][idx].any()) else S // 2
        refocused = None
        for a in range(S):
            delta = scale[a] * (z - z[a])
            fa = [h[a:a + 1].expand(S, *h.shape[1:]) for h in feats]
            bf = from_net(G.decode_bf(G.R(fa, delta, px[a].expand(S)), x01.shape[-2:],
                                      None if mod is None else mod[a].expand(S)))
            bf = bf.float().clamp(0, 1)
            others = [b for b in range(S) if b != a]
            if others:
                l1s.append((bf[others] - x01[others]).abs().mean((1, 2, 3)).cpu())
                ssims.append(_ssim(bf[others], x01[others]).cpu())
                l1_in.append((x01[a:a + 1] - x01[others]).abs().mean((1, 2, 3)).cpu())
            if a == a0:
                refocused = bf.cpu()
        if gi == 0 and out_dir is not None:
            fluo = model.predict(x01.cpu(), cfg.eval_batch, VS["modality"][idx] if film else None, px.cpu())
            panel = (x01.cpu(), refocused, fluo, VS["Y"][idx[0]], VS["M"][idx[0]], z.cpu(), a0)
    zh, zt = torch.cat(zh_all), torch.cat(z_all)
    out = {"val_refocus_l1": float(torch.cat(l1s).mean()) if l1s else float("nan"),
           "val_refocus_ssim": float(torch.cat(ssims).mean()) if ssims else float("nan"),
           "val_refocus_l1_input": float(torch.cat(l1_in).mean()) if l1_in else float("nan"),
           "val_focus_mae": float((zh - zt).abs().mean()) if len(zt) else float("nan")}
    stats = G.R.stats()
    out.update({f"omega_l{level}": m for level, _, m, _, _ in stats})
    log(f"  refocus: L1 {out['val_refocus_l1']:.4f} (input as the prediction {out['val_refocus_l1_input']:.4f}), "
        f"SSIM {out['val_refocus_ssim']:.3f}, focus MAE {out['val_focus_mae']:.3f} µm ({len(zt)} patches); mean |ω| "
        "per level " + " ".join(f"{m:.2g}" for _, n, m, _, _ in stats if n))
    limit = threshold(G.R, cfg)
    low = collapsed(G.R, limit)
    if low:
        what = "mean |ω| / the physics'" if spectral(G.R) else "mean |ω|·4^level"
        log(f"WARNING: refocus ω has collapsed at level(s) {low} ({what} < {limit}): the features there no longer "
            "change with focus (plain focus invariance)")
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        tag = f"epoch_{epoch:03d}"
        _plot_focus(out_dir / f"{tag}_focus.png", zt.numpy(), zh.numpy(), out["val_focus_mae"], epoch)
        _plot_omega(out_dir / f"{tag}_omega.png", G.R, stats, epoch)
        if panel is not None:
            _plot_panel(out_dir / f"{tag}_panel.png", *panel, cfg.organelles, epoch)
    return out


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _plot_focus(path, z, zh, mae, epoch):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(4, 4))
    if len(z):
        lim = max(1e-3, float(np.abs(np.concatenate([z, zh])).max())) * 1.1
        ax.plot([-lim, lim], [-lim, lim], color="0.6", lw=1)
        ax.scatter(z, zh, s=12)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xlabel("z (µm from the best focus)"); ax.set_ylabel("ẑ")
    ax.set_title(f"epoch {epoch}: focus MAE {mae:.3f}")
    fig.tight_layout(); fig.savefig(path, dpi=100); plt.close(fig)


def _plot_omega(path, R, stats, epoch):
    if spectral(R):
        return _plot_curves(path, R, stats, epoch)
    plt = _plt()
    levels = [s for s in stats if s[1]]
    fig, axes = plt.subplots(1, max(1, len(levels)), figsize=(2.6 * max(1, len(levels)), 2.6), squeeze=False)
    for ax, (level, n, m, scaled, turns) in zip(axes[0], levels):
        ax.hist(R.omega[level].detach().cpu().numpy(), bins=min(20, max(3, n)))
        ax.set_title(f"level {level}{'' if turns else ' (fixed)'}\n|ω| {m:.2g}, ×4^l {scaled:.2g}", fontsize=8)
        ax.tick_params(labelsize=7)
    fig.suptitle(f"epoch {epoch}: ω per level (rad/µm)", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=100); plt.close(fig)


def _plot_curves(path, R, stats, epoch, f_max=2.5):
    plt = _plt()
    levels = [s for s in stats if s[1]] if R.per_level else [s for s in stats if s[1]][-1:]
    fig, axes = plt.subplots(1, max(1, len(levels)), figsize=(3.2 * max(1, len(levels)), 2.8), squeeze=False)
    f = torch.linspace(0, f_max, 128, device=R.log_pixel.device)
    for ax, (level, n, m, strength, turns) in zip(axes[0], levels):
        w, physics = R.curves(level, f)
        for j in np.linspace(0, n - 1, min(n, 8)).round().astype(int):
            ax.plot(f.cpu(), w[:, j].cpu(), lw=0.8)
        ax.plot(f.cpu(), physics.cpu(), "k--", lw=1.2, label="physics")
        ax.set_title(f"{'level ' + str(level) if R.per_level else 'all levels'}: |ω|/physics {strength:.2f}",
                     fontsize=8)
        ax.set_xlabel("|f| (cycles/µm)", fontsize=7); ax.tick_params(labelsize=7); ax.legend(fontsize=6)
    fig.suptitle(f"epoch {epoch}: ω_j(|f|) (rad/µm), pixel size where unknown {float(R.log_pixel.exp()):.3f} µm",
                 fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=100); plt.close(fig)


def _plot_panel(path, slices, refocused, fluo, target, present, z, a0, organelles, epoch):
    plt = _plt()
    S = len(slices)
    j = int(np.flatnonzero(present.numpy())[0]) if bool(present.any()) else 0
    fig, axes = plt.subplots(3, S + 1, figsize=(1.8 * (S + 1), 5.6), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for b in range(S):
        axes[0, b].imshow(slices[b, 0], cmap="gray", vmin=0, vmax=1)
        axes[0, b].set_title(f"z {z[b]:.0f}" + (" (from)" if b == a0 else ""), fontsize=8)
        if refocused is not None:
            axes[1, b].imshow(refocused[b, 0], cmap="gray", vmin=0, vmax=1)
            axes[1, b].set_title(f"refocused {z[b] - z[a0]:+.0f}", fontsize=8)
        axes[2, b].imshow(fluo[b, j], cmap="magma", vmin=0, vmax=1)
        axes[2, b].set_title(f"{organelles[j]} from z {z[b]:.0f}", fontsize=8)
    axes[2, S].imshow(target[j], cmap="magma", vmin=0, vmax=1)
    axes[2, S].set_title("target" if bool(present[j]) else "(no target)", fontsize=8)
    axes[0, S].text(0, 0.5, "real slices", fontsize=8); axes[1, S].text(0, 0.5, "bright field\nrefocused", fontsize=8)
    fig.suptitle(f"epoch {epoch}", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=90); plt.close(fig)


def finite(row):
    """The row without NaN values (metrics.csv leaves them empty)."""
    return {k: v for k, v in row.items() if not (isinstance(v, float) and math.isnan(v))}
