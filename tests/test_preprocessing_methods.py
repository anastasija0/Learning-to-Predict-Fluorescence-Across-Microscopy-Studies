"""The three preprocessing experiments of configs/lmc2/{flatfield,denoise,fourier}.yaml: the flat-field correction of
the input (preprocessing/flatfield.py), the denoising of the training targets (model/denoise.py) and the Fourier
amplitude mixing of the input (preprocessing/augment.fourier_mix)."""
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")

from model import denoise as D  # noqa: E402
from preprocessing import flatfield as FF  # noqa: E402
from preprocessing.augment import fourier_mix  # noqa: E402


def cells(H, W, seed=0):
    """A transmitted-light-like image: small bright and dark blobs on 1, under a strong illumination ramp."""
    rng = np.random.default_rng(seed)
    img = np.ones((H, W), np.float32)
    yy, xx = np.mgrid[:H, :W]
    for _ in range(40):
        cy, cx, r, a = rng.uniform(0, H), rng.uniform(0, W), rng.uniform(3, 8), rng.uniform(-0.3, 0.3)
        img += a * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r * r))
    ramp = 0.4 + 1.2 * xx / W + 0.3 * yy / H                 # uneven illumination
    return (1000 * img * ramp).astype(np.uint16), img


# ============================================================================ flat field
def test_flatfield_removes_the_ramp_and_keeps_the_cells():
    raw, truth = cells(256, 320)
    out = FF.correct(raw, 0.125)
    assert out.shape == raw.shape and out.dtype == np.float32
    # the illumination is gone: the left and right thirds have about the same level after, not before
    left, right = out[:, :100].mean(), out[:, -100:].mean()
    assert abs(left - right) / out.mean() < 0.1
    assert raw[:, -100:].mean() / raw[:, :100].mean() > 2
    # the cells are kept: the corrected image follows the ramp-free one, far better than the raw image does
    r_out = np.corrcoef(out.ravel(), truth.ravel())[0, 1]
    r_raw = np.corrcoef(raw.ravel().astype(float), truth.ravel())[0, 1]
    assert r_out > 0.85 and r_out > r_raw + 0.3


def test_flatfield_window_is_the_whole_image_cropped():
    raw, _ = cells(200, 300, seed=1)
    g = FF.coarse(raw, 0.125)
    whole = FF.correct(raw, 0.125)
    for y, x, h, w in [(0, 0, 57, 57), (13, 101, 64, 80), (143, 243, 57, 57)]:
        part = FF.correct_window(raw[y:y + h, x:x + w], g, 200, 300, y, x)
        np.testing.assert_allclose(part, whole[y:y + h, x:x + w], rtol=1e-6)


def test_flatfield_maps_file(tmp_path):
    a, _ = cells(128, 160, seed=2)
    b, _ = cells(96, 96, seed=3)
    rows = [(7, z, *im.shape, *FF.plane_maps(im, 0.125, [1.0, 99.8])) for z, im in ((0, a), (3, b))]
    maps = FF.Maps(FF.write_maps(rows, tmp_path / "maps.npz", 0.125, [1.0, 99.8]))
    assert len(maps) == 2 and maps.frac == 0.125 and maps.find(7, 3) == 1 and maps.find(8, 0) is None
    j = maps.find(7, 0)
    np.testing.assert_allclose(maps.correct(j, a[10:70, 20:90], 10, 20), FF.correct(a, 0.125)[10:70, 20:90],
                               rtol=1e-6)
    lo, hi = maps.percentiles(j, 1.0, 99.8)
    from preprocessing.images import percentiles
    assert (lo, hi) == pytest.approx(percentiles(FF.correct(a, 0.125), 1.0, 99.8))
    with pytest.raises(SystemExit):
        maps.percentiles(j, 2.0, 99.8)


def test_load_image_flatfield(tmp_path):
    import tifffile
    from preprocessing.images import load_image
    raw, _ = cells(128, 128, seed=4)
    path = tmp_path / "image_1_BF_z0.ome.tiff"
    tifffile.imwrite(path, raw)
    plain = load_image(path, 1.0, 99.8)
    flat = load_image(path, 1.0, 99.8, prange=(0.0, 1.0), flatfield=0.125)      # the stored range is ignored
    assert 0 <= flat.min() and flat.max() <= 1 and flat.shape == raw.shape
    # the ramp dominates the plain normalisation, not the corrected one
    assert plain[:, -40:].mean() - plain[:, :40].mean() > 0.3
    assert abs(flat[:, -40:].mean() - flat[:, :40].mean()) < 0.1


# ============================================================================ Fourier amplitude mixing
def test_fourier_mix():
    torch.manual_seed(0)
    x = torch.rand(6, 1, 33, 33)
    assert torch.equal(fourier_mix(x, 0.0), x)                # off
    assert torch.equal(fourier_mix(x[:1], 1.0, p=1.0), x[:1])  # nobody to mix with
    assert torch.equal(fourier_mix(x, 1.0, p=0.0), x)
    y = fourier_mix(x, 0.5, beta=0.1, p=1.0)
    assert y.shape == x.shape and y.min() >= 0 and y.max() <= 1 and not torch.equal(x, y)
    # only the low frequencies move: the high ones of the amplitude are those of x
    hi = (torch.fft.fftfreq(33).abs() > 0.1)
    keep = hi[:, None] | hi[None, :]
    inside = (x * 0 + y > 0) & (y < 1)                        # no clipping on this draw
    if bool(inside.all()):
        torch.testing.assert_close(torch.fft.fft2(y).abs()[..., keep], torch.fft.fft2(x).abs()[..., keep],
                                   atol=1e-3, rtol=1e-3)


def test_fourier_mix_formula():
    torch.manual_seed(0)
    z = torch.rand(2, 1, 16, 16) * 0.2 + 0.4
    Z = torch.fft.fft2(z)
    other = torch.roll(Z.abs(), 1, 0)                         # with 2 patches the other one is always the next
    lam = torch.rand(2, generator=torch.Generator().manual_seed(3))   # fourier_mix's first draw: lam ~ U(0, 1)
    out = fourier_mix(z, 1.0, beta=0.5, p=1.0, generator=torch.Generator().manual_seed(3))
    expected = torch.fft.ifft2(torch.polar(Z.abs() + lam.view(2, 1, 1, 1) * (other - Z.abs()),
                                           torch.angle(Z))).real.clamp(0, 1)
    torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-5)


# ============================================================================ target denoising
def test_blind_spots_only_present_channels_and_neighbours():
    torch.manual_seed(0)
    y = torch.arange(2 * 3 * 20 * 20, dtype=torch.float32).view(2, 3, 20, 20)   # every value distinct
    present = torch.tensor([[True, False, True], [False, True, False]])
    inp, masked = D.blind_spots(y, present, fraction=0.2)
    assert masked.any()
    assert not masked[~present].any()                                         # absent channels untouched
    assert torch.equal(inp[~masked], y[~masked])
    assert not (inp[masked] == y[masked]).any()                               # never the pixel itself ...
    n, c, i, j = masked.nonzero()[0].tolist()
    v = inp[n, c, i, j].item()                                                # ... but a neighbour of it
    src = (y[n, c] == v).nonzero()[0].tolist()
    assert abs(src[0] - i) <= 2 and abs(src[1] - j) <= 2


def test_n2v_fits_and_denoises():
    torch.manual_seed(0)
    clean = torch.zeros(8, 1, 2, 64, 64)
    yy, xx = torch.meshgrid(torch.arange(64.0), torch.arange(64.0), indexing="ij")
    for k in range(8):
        cy, cx = 16 + 4 * k, 48 - 3 * k
        clean[k, 0, 0] = 0.6 * torch.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / 60)
        clean[k, 0, 1] = 0.3 + 0.3 * torch.sin(xx / 6)
    noisy = (clean + 0.08 * torch.randn_like(clean)).clamp(0, 1)
    mask = torch.tensor([[1.0, 1.0]]).repeat(8, 1)
    batches = [(None, noisy[i:i + 4], mask[i:i + 4]) for i in (0, 4)]
    net = D.fit_n2v(batches, 2, 300, torch.device("cpu"), log=lambda *a: None, amp=False, fraction=0.03)
    d = D.TargetDenoiser("n2v", net=net)
    y = noisy.flatten(0, 1)
    out = d(y, mask)
    assert out.shape == y.shape and out.min() >= 0 and out.max() <= 1
    err_noisy = ((y - clean.flatten(0, 1)) ** 2).mean()
    err_out = ((out - clean.flatten(0, 1)) ** 2).mean()
    assert err_out < err_noisy                                                # closer to the clean images


def test_target_denoiser_keeps_absent_channels_and_odd_sizes():
    torch.manual_seed(0)
    y = torch.rand(3, 2, 33, 33)
    y[:, 1] = 0
    mask = torch.tensor([[1.0, 0.0]] * 3)
    g = D.TargetDenoiser("gaussian", sigma=1.5)
    out = g(y, mask)
    assert torch.equal(out[:, 1], y[:, 1]) and out[:, 0].std() < y[:, 0].std()
    n2v = D.TargetDenoiser("n2v", net=D.SmallUNet(2).eval())
    assert n2v(y, mask).shape == y.shape                                       # 33 px: padded to 36, cropped back


def test_build_from_config(tmp_path):
    cfg = SimpleNamespace(target_denoise="gaussian:2", organelles=["Nucleus"], n2v_steps=5, amp=False)
    d = D.build(cfg, tmp_path, None, torch.device("cpu"), log=lambda *a: None)
    assert d.kind == "gaussian" and d.sigma == 2.0
    assert D.build(SimpleNamespace(target_denoise=""), tmp_path, None, torch.device("cpu")) is None
    torch.manual_seed(0)
    cfg = SimpleNamespace(target_denoise="n2v", organelles=["Nucleus", "Actin"], n2v_steps=3, amp=False)
    batches = lambda: [(None, torch.rand(2, 1, 2, 40, 40), torch.ones(2, 2))]
    d = D.build(cfg, tmp_path, batches, torch.device("cpu"), log=lambda *a: None)
    assert d.kind == "n2v" and (tmp_path / D.FILE).exists()
    again = D.build(cfg, tmp_path, None, torch.device("cpu"), log=lambda *a: None)   # reloaded, not trained
    y = torch.rand(1, 2, 40, 40)
    torch.testing.assert_close(again(y), d(y))


# ============================================================================ the settings
def test_config_settings():
    from training import config as C
    cfg = C._build({"target_denoise": "N2V", "flatfield": 0.125, "aug_fourier": 0.5})
    assert cfg.target_denoise == "n2v" and cfg.flatfield == 0.125 and cfg.aug_fourier_beta == 0.1
    assert C._build({"target_denoise": "gaussian:1.5"}).target_denoise == "gaussian:1.5"
    for bad in ("median", "gaussian:0", "gaussian:x"):
        with pytest.raises(SystemExit):
            C._build({"target_denoise": bad})
    with pytest.raises(SystemExit):
        C._build({"aug_fourier_beta": 0.0})
