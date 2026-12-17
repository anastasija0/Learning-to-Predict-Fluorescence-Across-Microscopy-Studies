"""Blending windows for stitching: every window is valid, the default is unchanged, and none adds seams."""
import argparse

import numpy as np
import pytest

from validation import windows as W
from validation.stitching import predict_image

torch = pytest.importorskip("torch")

ALL = list(W.WINDOWS)


@pytest.mark.parametrize("name", ALL)
def test_every_window_is_a_valid_blending_window(name):
    w = W.window2d(64, name)
    assert w.shape == (64, 64) and w.dtype == np.float32 and np.isfinite(w).all()
    assert w.min() > 0 and 0.99 <= w.max() <= 1.0                         # every pixel keeps a weight (the scale
                                                                          # doesn't matter: blending divides by it)
    assert np.allclose(w, w[::-1]) and np.allclose(w, w.T)                # symmetric
    assert w[32, 32] >= w[0, 32] and w[32, 32] >= w[0, 0]                 # centre counts at least as much


def test_the_default_is_the_window_of_earlier_versions():
    old = np.hanning(258)[1:-1].astype(np.float32)
    assert np.array_equal(W.window2d(256, None), np.outer(old, old))
    assert np.array_equal(W.window2d(256, "hann"), W.window2d(256, {"name": "hann"}))


def test_parameters_and_modifiers():
    x = W.window2d(101, "tukey:alpha=0")[50]
    assert np.allclose(x, 1)                                              # alpha 0: boxcar
    tukey1 = W.window2d(101, {"name": "tukey", "alpha": 1.0})
    hann = W.window2d(101, {"name": "hann", "floor": 0.0})
    assert np.allclose(tukey1, hann, atol=1e-6)                           # alpha 1: hann
    flat = W.window2d(100, "hann:flat=0.5")[50]
    assert np.allclose(flat[30:70], 1) and flat[0] < 0.01                 # a flat centre, the taper on the margins
    p2 = W.window2d(100, "hann:power=2,floor=0")
    assert np.allclose(p2, W.window2d(100, "hann:floor=0") ** 2, atol=1e-6)
    radial = W.window2d(64, "gaussian:sigma=0.3,shape=radial")
    assert radial[0, 0] < radial[0, 32] < radial[32, 32]                  # round: corners lowest
    cos = W.window2d(64, "general_cosine:coefficients=[0.42,0.5,0.08]")
    assert np.allclose(cos, W.window2d(64, "blackman"), atol=1e-6)


def test_scipy_windows():
    pytest.importorskip("scipy")
    w = W.window2d(64, "scipy:chebwin:at=100")
    assert w.min() > 0 and w.max() == pytest.approx(1.0)
    with pytest.raises(SystemExit, match="has no"):
        W.window2d(64, "scipy:nope")


def test_mistakes():
    for spec, msg in [("hanning", "one of"), ("tukey:beta=2", "unknown parameters"), ("tukey:alpha=2", "outside"),
                      ("hann:flat=1", "outside"), ("hann:shape=round", "separable or radial"),
                      ("tukey:alpha", "param=value"), ({"name": "gaussian", "sigma": 0}, "outside")]:
        with pytest.raises(SystemExit, match=msg):
            W.window2d(32, spec)


class Constant:
    """A 'model' predicting the same value everywhere, in C channels."""
    def __init__(self, value, channels=2):
        self.value, self.channels = value, channels

    def predict(self, x, batch):
        return torch.full((x.shape[0], self.channels, *x.shape[2:]), self.value)


@pytest.mark.parametrize("spec", ALL + ["tukey:alpha=0.2,flat=0.3", "gaussian:shape=radial", "hann:power=3"])
@pytest.mark.parametrize("stride", [16, 24, 32])
def test_no_window_adds_seams(spec, stride):
    """The weighted average of identical predictions is that prediction, wherever the tiles overlap."""
    out = predict_image(Constant(0.7), np.zeros((70, 90), np.float32), 32, stride, window=spec)
    assert out.shape == (2, 70, 90) and np.allclose(out, 0.7, atol=1e-5)


def test_config_takes_a_window(tmp_path):
    from training import config as C
    ns = argparse.Namespace(**{f.name: None for f in C.fields(C.Config)}, config=None)
    ns.eval_window = "planck:epsilon=0.2"
    assert C.from_args(ns).eval_window == "planck:epsilon=0.2"
    f = tmp_path / "c.yaml"
    f.write_text("evaluation: {eval_window: {name: tukey, alpha: 0.3, flat: 0.2}}\n")
    ns = argparse.Namespace(**{f_.name: None for f_ in C.fields(C.Config)}, config=str(f))
    assert W.describe(C.from_args(ns).eval_window) == "tukey(alpha=0.3, flat=0.2)"
    ns.eval_window = "tukey:alpha=7"
    with pytest.raises(SystemExit, match="outside"):
        C.from_args(ns)
