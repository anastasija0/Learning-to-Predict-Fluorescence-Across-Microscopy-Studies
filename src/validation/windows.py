"""Blending windows for stitching overlapping tile predictions into whole images (validation/stitching.py).

A tile's prediction is least reliable near its edges: there the network sees only part of the cells, and its
convolutions pad. Whole images are therefore predicted as overlapping tiles, each weighted by a window that is
high in the centre and low at the edges, and the weighted predictions are averaged (divided by the summed
weights): every pixel's value comes mostly from tiles where it was near the middle, and the seams of the tiling
fade. Which window works best depends on the model and the overlap (evaluation: eval_stride), so all of these
can be chosen and tuned in the config:

    evaluation:
      eval_window: hann                                     # a name
      eval_window: {name: tukey, alpha: 0.3, flat: 0.2}     # a name and its parameters
    --eval-window tukey:alpha=0.3,flat=0.2                  # the same as a flag

Windows, as functions of the position x in the tile (-1 at one edge, 0 in the centre, 1 at the other; all are 1
in the centre), with their parameters and defaults:

    boxcar                       1: plain averaging of the overlapping tiles
    triangle                     1 - |x| (Bartlett)
    hann                         (1 + cos(pi x)) / 2: the default
    hamming(alpha=0.54)          alpha + (1 - alpha) cos(pi x): generalised Hamming (alpha 0.5 = hann)
    cosine                       cos(pi x / 2) (sine window)
    blackman, blackman_harris, nuttall, blackman_nuttall, flattop       sums of cosines, ever narrower
    general_cosine(coefficients=[0.5, 0.5])   sum of a_k cos(k pi x), normalised to 1 in the centre
    tukey(alpha=0.5)             flat over 1 - alpha of the tile, a cosine taper on the rest (0: boxcar, 1: hann)
    gaussian(sigma=0.4)          exp(-x^2 / (2 sigma^2)), sigma in half-tiles
    generalized_gaussian(sigma=0.5, p=4)   exp(-|x / sigma|^p): flatter top as p grows
    kaiser(beta=8.6)             I0(beta sqrt(1 - x^2)) / I0(beta)
    exponential(tau=0.4)         exp(-|x| / tau) (Poisson)
    welch                        1 - x^2
    parzen                       piecewise cubic (de la Vallee Poussin)
    bohman                       (1 - |x|) cos(pi |x|) + sin(pi |x|) / pi
    lanczos                      sinc(x)
    bartlett_hann                0.62 - 0.24 |x| + 0.38 cos(pi x)
    planck(epsilon=0.25)         flat in the centre, a smooth (infinitely differentiable) taper on the outer
                                 epsilon of each side
    scipy:<name>                 any window of scipy.signal.windows, its arguments as parameters
                                 (e.g. scipy:chebwin with at=100, scipy:dpss with NW=2.5)

Modifiers, for any window:

    flat=0.0         the central fraction of the tile keeps full weight; the window shapes only the margins.
                     With overlapping tiles (eval_stride below the patch size) blending then happens only where
                     the margins overlap, and the centre of every tile is used as predicted
    power=1.0        the window raised to this power: above 1 the edges count even less, below 1 more
    floor=1e-4       no weight below this fraction of the peak, so every pixel keeps a weight (windows reaching
                     0 or below, like flattop, and radial corners)
    shape=separable  separable: the product of the 1D window along y and x | radial: the 1D window of the distance
                     to the centre (round)

python -m validation.windows lists them; --plot windows.png draws them.
"""
from __future__ import annotations

import functools
import math

import numpy as np

COSINE_SUMS = {              # a_k of sum a_k cos(k pi x): the usual cosine-sum windows on x in [-1, 1]
    "hann": (0.5, 0.5),
    "blackman": (0.42, 0.5, 0.08),
    "blackman_harris": (0.35875, 0.48829, 0.14128, 0.01168),
    "nuttall": (0.355768, 0.487396, 0.144232, 0.012604),
    "blackman_nuttall": (0.3635819, 0.4891775, 0.1365995, 0.0106411),
    "flattop": (0.21557895, 0.41663158, 0.277263158, 0.083578947, 0.006947368),
}


def _cosine_sum(x, coefficients):
    a = np.asarray(coefficients, dtype=np.float64)
    return sum(c * np.cos(k * np.pi * x) for k, c in enumerate(a)) / a.sum()


def _tukey(x, alpha):
    ax = np.abs(x)
    if alpha <= 0:
        return np.ones_like(x)
    edge = 1 - alpha
    return np.where(ax <= edge, 1.0, 0.5 * (1 + np.cos(np.pi * np.clip((ax - edge) / alpha, 0, 1))))


def _parzen(x):
    ax = np.abs(x)
    return np.where(ax <= 0.5, 1 - 6 * ax ** 2 + 6 * ax ** 3, 2 * (1 - ax) ** 3)


def _planck(x, epsilon):
    t = (1 - np.abs(x)) / (2 * epsilon)                       # 0 at the edge, 1 where the taper ends
    out = np.ones_like(x)
    inside = (t > 0) & (t < 1)
    ti = t[inside]
    out[inside] = 1 / (1 + np.exp(1 / ti - 1 / (1 - ti)))
    out[t <= 0] = 0
    return out


# name: (function of x and the parameters, default parameters)
WINDOWS = {
    "boxcar": (lambda x: np.ones_like(x), {}),
    "triangle": (lambda x: 1 - np.abs(x), {}),
    "hann": (lambda x: _cosine_sum(x, COSINE_SUMS["hann"]), {}),
    "hamming": (lambda x, alpha: alpha + (1 - alpha) * np.cos(np.pi * x), {"alpha": 0.54}),
    "cosine": (lambda x: np.cos(np.pi * x / 2), {}),
    **{name: (functools.partial(_cosine_sum, coefficients=a), {}) for name, a in COSINE_SUMS.items() if name != "hann"},
    "general_cosine": (lambda x, coefficients: _cosine_sum(x, coefficients), {"coefficients": [0.5, 0.5]}),
    "tukey": (_tukey, {"alpha": 0.5}),
    "gaussian": (lambda x, sigma: np.exp(-0.5 * (x / sigma) ** 2), {"sigma": 0.4}),
    "generalized_gaussian": (lambda x, sigma, p: np.exp(-np.abs(x / sigma) ** p), {"sigma": 0.5, "p": 4.0}),
    "kaiser": (lambda x, beta: np.i0(beta * np.sqrt(np.clip(1 - x ** 2, 0, 1))) / np.i0(beta), {"beta": 8.6}),
    "exponential": (lambda x, tau: np.exp(-np.abs(x) / tau), {"tau": 0.4}),
    "welch": (lambda x: 1 - x ** 2, {}),
    "parzen": (_parzen, {}),
    "bohman": (lambda x: (1 - np.abs(x)) * np.cos(np.pi * np.abs(x)) + np.sin(np.pi * np.abs(x)) / np.pi, {}),
    "lanczos": (lambda x: np.sinc(x), {}),
    "bartlett_hann": (lambda x: 0.62 - 0.24 * np.abs(x) + 0.38 * np.cos(np.pi * x), {}),
    "planck": (_planck, {"epsilon": 0.25}),
}
MODIFIERS = {"flat": 0.0, "power": 1.0, "floor": 1e-4, "shape": "separable"}
DEFAULT = "hann"
RANGES = {                   # parameter: (low, high, low included, high included)
    "alpha": (0, 1, True, True), "sigma": (0, math.inf, False, True), "p": (0, math.inf, False, True),
    "beta": (0, math.inf, True, True), "tau": (0, math.inf, False, True), "epsilon": (0, 0.5, False, True),
    "flat": (0, 1, True, False), "power": (0, math.inf, False, True), "floor": (0, 1, True, False),
}


def _value(text):
    """A parameter value from the flag syntax: a number, a [list], or text."""
    text = text.strip()
    if text.startswith("[") and text.endswith("]"):
        return [_value(v) for v in text[1:-1].split(",") if v.strip()]
    try:
        return float(text)
    except ValueError:
        return text


def _split(text):
    """Split 'a=1,b=[1,2],c=x' at the commas outside brackets."""
    parts, depth, cur = [], 0, ""
    for ch in text:
        depth += (ch == "[") - (ch == "]")
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    return parts + ([cur] if cur.strip() else [])


def parse(spec):
    """(name, parameters, modifiers) of a window spec: None / 'hann' / 'tukey:alpha=0.3,flat=0.1' /
    {name: tukey, alpha: 0.3, flat: 0.1}; SystemExit on an unknown window, parameter or value out of range."""
    if spec is None or spec == "":
        spec = DEFAULT
    if isinstance(spec, str):
        name, _, rest = spec.strip().partition(":")
        if name == "scipy" and rest:                              # scipy:<name>:a=1
            sub, _, rest = rest.partition(":")
            name = f"scipy:{sub}"
        params = {}
        for item in _split(rest):
            key, eq, value = item.partition("=")
            if not eq:
                raise SystemExit(f"window {spec!r}: expected name:param=value,...")
            params[key.strip()] = _value(value)
    elif isinstance(spec, dict):
        params = dict(spec)
        name = str(params.pop("name", DEFAULT))
    else:
        raise SystemExit(f"window: a name, 'name:param=value,...' or {{name: ..., param: ...}}; got {spec!r}")
    name = name.strip().lower()
    modifiers = {k: params.pop(k, v) for k, v in MODIFIERS.items()}
    if name.startswith("scipy:"):
        try:
            import scipy.signal.windows as sw
        except ImportError:
            raise SystemExit("scipy windows need scipy (it comes with scikit-image)") from None
        if not hasattr(sw, name[6:]):
            raise SystemExit(f"window {name}: scipy.signal.windows has no {name[6:]}")
    elif name in WINDOWS:
        defaults = WINDOWS[name][1]
        unknown = set(params) - set(defaults)
        if unknown:
            raise SystemExit(f"window {name}: unknown parameters {sorted(unknown)}; it takes "
                             f"{sorted(defaults) or 'none'} and the modifiers {sorted(MODIFIERS)}")
        params = {**defaults, **params}
    else:
        raise SystemExit(f"window {name!r}: one of {sorted(WINDOWS)} or scipy:<name>")
    if modifiers["shape"] not in ("separable", "radial"):
        raise SystemExit(f"window {name}: shape is separable or radial, got {modifiers['shape']!r}")
    for key, value in {**params, **modifiers}.items():
        if key in RANGES:
            lo, hi, lo_in, hi_in = RANGES[key]
            try:
                v = float(value)
            except (TypeError, ValueError):
                raise SystemExit(f"window {name}: {key} must be a number, got {value!r}") from None
            if not ((v > lo or (lo_in and v == lo)) and (v < hi or (hi_in and v == hi))):
                raise SystemExit(f"window {name}: {key}={value} is outside {'[' if lo_in else '('}{lo}, {hi}"
                                 f"{']' if hi_in else ')'}")
    return name, params, modifiers


def profile(name, params, x):
    """The 1D window at positions x in [-1, 1] (before the modifiers)."""
    if name.startswith("scipy:"):
        import scipy.signal.windows as sw
        fine = np.linspace(-1, 1, 4097)
        w = np.asarray(getattr(sw, name[6:])(len(fine), **params), dtype=np.float64)
        return np.interp(x, fine, w / w.max())
    fn, _ = WINDOWS[name]
    return np.asarray(fn(np.asarray(x, dtype=np.float64), **params), dtype=np.float64)


def _remap(ax, flat):
    """|x| with the central `flat` fraction mapped to 0 (full weight) and the rest stretched over [0, 1]."""
    return np.clip((ax - flat) / (1 - flat), 0, 1) if flat > 0 else ax


@functools.lru_cache(maxsize=64)
def _window2d(n, key):
    """key: the spec frozen by _key (hashable, lists as tuples)."""
    name, params, modifiers = parse({k: list(v) if isinstance(v, tuple) else v for k, v in key})
    if name == DEFAULT and not params and modifiers == MODIFIERS:     # exactly the window of earlier versions
        w = np.hanning(n + 2)[1:-1].astype(np.float32)
        return np.outer(w, w)
    x = np.arange(1, n + 1) / (n + 1) * 2 - 1                         # pixel positions, strictly inside (-1, 1)
    flat, power, floor = float(modifiers["flat"]), float(modifiers["power"]), float(modifiers["floor"])

    def shaped(ax):
        w = profile(name, params, _remap(ax, flat))
        w = np.clip(w / max(float(profile(name, params, np.zeros(1))[0]), 1e-12), 0, None) ** power
        return np.maximum(w, floor)

    if modifiers["shape"] == "radial":
        r = np.sqrt(x[:, None] ** 2 + x[None, :] ** 2)
        w2 = shaped(np.minimum(r, 1.0))
    else:
        w1 = shaped(np.abs(x))
        w2 = np.outer(w1, w1)
    return (w2 / w2.max()).astype(np.float32)


def _key(spec):
    name, params, modifiers = parse(spec)
    freeze = lambda v: tuple(v) if isinstance(v, list) else v
    return tuple(sorted({"name": name, **{k: freeze(v) for k, v in params.items()}, **modifiers}.items()))


def window2d(n, spec=None):
    """The (n, n) float32 blending window of a spec (see the module docstring); strictly positive, 1 at its peak
    (the default Hann is kept exactly as earlier versions made it: its peak, between two pixels for an even n, is
    just under 1; the scale doesn't matter, blending divides by the summed weights)."""
    return _window2d(int(n), _key(spec)).copy()


def describe(spec):
    """'tukey(alpha=0.3, flat=0.2)': a spec as text, for logs."""
    name, params, modifiers = parse(spec)
    changed = {**params, **{k: v for k, v in modifiers.items() if v != MODIFIERS[k]}}
    return name + (f"({', '.join(f'{k}={v}' for k, v in changed.items())})" if changed else "")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="The blending windows for stitching tile predictions.")
    parser.add_argument("--plot", metavar="PNG", help="draw every window (1D profile and 2D) to this file")
    parser.add_argument("--window", action="append", default=[], help="only these specs (repeatable), e.g. "
                                                                      "tukey:alpha=0.3,flat=0.2")
    parser.add_argument("--patch", type=int, default=256)
    args = parser.parse_args()
    specs = args.window or list(WINDOWS)
    print(f"{'window':<44} {'edge weight':>11} {'weight > 0.5':>12}   (per 1D profile, patch {args.patch})")
    for spec in specs:
        w = window2d(args.patch, spec)[args.patch // 2]
        print(f"{describe(spec):<44} {w[0]:>11.4f} {np.mean(w > 0.5):>11.0%}")
    print(f"\nmodifiers for any window: {', '.join(f'{k}={v}' for k, v in MODIFIERS.items())}; also scipy:<name>")
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        cols = min(6, len(specs))
        rows = math.ceil(len(specs) / cols)
        fig, axes = plt.subplots(rows * 2, cols, figsize=(2.6 * cols, 4.8 * rows), squeeze=False)
        for i, spec in enumerate(specs):
            r, c = 2 * (i // cols), i % cols
            w = window2d(args.patch, spec)
            axes[r, c].plot(np.linspace(-1, 1, args.patch), w[args.patch // 2])
            axes[r, c].set_ylim(-0.05, 1.05)
            axes[r, c].set_title(describe(spec), fontsize=8)
            axes[r + 1, c].imshow(w, cmap="viridis", vmin=0, vmax=1)
            axes[r + 1, c].set_axis_off()
        for i in range(len(specs), rows * cols):
            axes[2 * (i // cols), i % cols].set_axis_off()
            axes[2 * (i // cols) + 1, i % cols].set_axis_off()
        fig.tight_layout()
        fig.savefig(args.plot, dpi=90)
        print("saved", args.plot)


if __name__ == "__main__":
    main()
