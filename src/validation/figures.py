"""Figures of predictions: sample grids during training and per-image panels of the evaluation."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def save_samples(path, X, P, Y, title, M=None, organelles=None):
    """Rows of input | prediction | target: X (n, H, W), P and Y (n, H, W), or (n, C, H, W) with a mask M (n, C):
    then a prediction | target pair per organelle (a missing target is left blank)."""
    if P.ndim == 3:
        P, Y = P[:, None], Y[:, None]
    n, C = P.shape[:2]
    names = organelles or [""] * C
    cols = [("input", lambda i: X[i])]
    for j in range(C):
        cols += [(f"prediction {names[j]}".strip(), lambda i, j=j: P[i, j]),
                 (f"target {names[j]}".strip(), lambda i, j=j: Y[i, j] if M is None or M[i, j] else None)]
    fig, axes = plt.subplots(n, len(cols), figsize=(2.5 * len(cols), 2.5 * n), squeeze=False)
    for i in range(n):
        for j, (name, get) in enumerate(cols):
            img = get(i)
            if img is not None:
                axes[i, j].imshow(img, cmap="gray", vmin=0, vmax=1)
            axes[i, j].set_axis_off()
            if i == 0:
                axes[i, j].set_title(name, fontsize=9 if C > 1 else None)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def save_panel(path, x, p, y, title):
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.4))
    for ax, img, name, kw in ((axes[0], x, "input", {}), (axes[1], p, "prediction", {}), (axes[2], y, "target", {}),
                              (axes[3], np.abs(p - y), "|prediction - target|", {"cmap": "magma"})):
        ax.imshow(img, **{"cmap": "gray", "vmin": 0, "vmax": 1, **kw})
        ax.set_title(name)
        ax.set_axis_off()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)
