"""model/spectral.py: the transfer-function swap (preprocessing.aug_otf) and the radial power-spectrum loss
(model.loss_spectral)."""
import pytest

torch = pytest.importorskip("torch")

from model.spectral import log_power_rings, otf_swap, spectral_loss  # noqa: E402

D4 = [lambda t: t, lambda t: torch.rot90(t, 1, (-2, -1)), lambda t: torch.rot90(t, 2, (-2, -1)),
      lambda t: torch.rot90(t, 3, (-2, -1)), lambda t: torch.flip(t, (-1,)), lambda t: torch.flip(t, (-2,)),
      lambda t: torch.rot90(torch.flip(t, (-1,)), 1, (-2, -1)), lambda t: torch.rot90(torch.flip(t, (-2,)), 1, (-2, -1))]


def blur(x, sigma):
    """Gaussian blur in Fourier space (periodic), any (..., P, P)."""
    h, w = x.shape[-2:]
    fy, fx = torch.fft.fftfreq(h)[:, None], torch.fft.fftfreq(w)[None, :]
    return torch.fft.ifft2(torch.fft.fft2(x) * torch.exp(-2 * (torch.pi * sigma) ** 2 * (fx ** 2 + fy ** 2))).real


def patches(n=4, size=65, seed=0):
    """Patches in [0, 1] around 0.5: a sharp one, a smooth one, and so on alternating."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 1, size, size, generator=g)
    x[1::2] = blur(x[1::2], 3.0) * 4
    return (0.5 + 0.08 * x / x.std((-2, -1), keepdim=True)).clamp(0, 1)


def test_the_swap_does_nothing_at_strength_or_probability_zero():
    x = patches()
    assert torch.equal(otf_swap(x, 0.0), x) and torch.equal(otf_swap(x, 1.0, p=0.0), x)


def test_the_swap_keeps_shape_range_and_mean():
    x = patches()
    torch.manual_seed(0)
    y = otf_swap(x, 1.0, p=1.0)
    assert y.shape == x.shape and y.dtype == x.dtype and float(y.min()) >= 0 and float(y.max()) <= 1
    assert torch.allclose(y.mean((-2, -1)), x.mean((-2, -1)), atol=2e-3)      # T(0) = 1 (only clipping moves it)
    assert not torch.allclose(y, x)


def ring_profile(x, rings=24):
    """Log mean Fourier amplitude per ring (DC left out) of patches (N, 1, P, P) -> (N, rings - 1)."""
    from model.spectral import radius, ring_means
    r = radius(*x.shape[-2:], x.device)
    ring = (r / r.max() * rings).long().clamp(max=rings - 1).flatten()
    amp = torch.fft.fft2(x.float()).abs().flatten(-2).flatten(0, 1)
    return torch.log(ring_means(amp, ring, rings) + 1e-6)[:, 1:]


def test_the_swap_moves_each_profile_toward_its_partner():
    x = patches(n=2)                                                          # sharp, smooth: each other's partner
    for seed in range(5):
        torch.manual_seed(seed)
        y = otf_swap(x, 1.0, p=1.0)
        px, py = ring_profile(x), ring_profile(y)
        before = (px - px.flip(0)).abs().mean(1)                              # distance to the partner's profile
        after = (py - px.flip(0)).abs().mean(1)
        assert bool((after < before).all())


def test_the_swap_commutes_with_rotations_and_flips():
    x = patches()
    torch.manual_seed(3)
    ref = otf_swap(x, 1.0, p=1.0)
    for g in D4:
        torch.manual_seed(3)                                                  # the same partners and strengths
        assert torch.allclose(otf_swap(g(x), 1.0, p=1.0), g(ref), atol=1e-5)


def test_the_spectral_loss_measures_sharpness_not_position_or_contrast():
    g = torch.Generator().manual_seed(0)
    a, b = torch.randn(2, 8, 64, 64, generator=g)                             # two images with the same spectrum
    assert float(spectral_loss(a, a)) == pytest.approx(0, abs=1e-6)
    assert float(spectral_loss(3 * a + 1, a)) == pytest.approx(0, abs=1e-5)  # contrast and offset: the other terms'
    same, blurred = float(spectral_loss(b, a)), float(spectral_loss(blur(a, 2.0), a))
    assert blurred > 5 * same                                                 # elsewhere but as sharp: small


def test_the_spectral_loss_is_invariant_to_rotations_and_flips():
    g = torch.Generator().manual_seed(1)
    a, b = torch.randn(2, 4, 65, 65, generator=g)
    base = float(spectral_loss(blur(a, 1.0), b))
    for t in D4:
        assert float(spectral_loss(t(blur(a, 1.0)), t(b))) == pytest.approx(base, rel=1e-4)


def test_complex_fourier_penalises_displacement_and_respects_d4_and_signal_masks():
    from model.spectral import complex_fourier_loss

    target = blur(torch.randn(2, 65, 65, generator=torch.Generator().manual_seed(13)), 1.5)
    shifted = target.roll(4, dims=-1)
    score = complex_fourier_loss(shifted, target)
    assert complex_fourier_loss(target, target).item() == 0
    assert score.item() > 0.1
    for transform in D4:
        assert complex_fourier_loss(transform(shifted), transform(target)).item() == pytest.approx(score.item(), abs=1e-5)
    flat = torch.zeros_like(target)
    prediction = torch.cat((shifted, flat)).requires_grad_()
    with_flat = complex_fourier_loss(prediction, torch.cat((target, flat)))
    assert with_flat.item() == pytest.approx(score.item())
    with_flat.backward()
    assert prediction.grad.isfinite().all() and prediction.grad[:2].abs().sum() > 0
    assert prediction.grad[2:].abs().sum() == 0


def test_the_reconstruction_loss_has_a_spectral_term_with_gradients():
    from types import SimpleNamespace
    from model.losses import ReconstructionLoss
    cfg = SimpleNamespace(loss_l1=1.0, loss_l2=0.0, loss_ssim=0.0, loss_pcc=0.0, loss_spectral=0.2)
    fake = (torch.rand(2, 3, 33, 33) * 2 - 1).requires_grad_()
    real = blur(torch.rand(2, 3, 33, 33), 1.0) * 2 - 1
    total, parts = ReconstructionLoss(cfg)(fake, real, torch.tensor([[1, 0, 1], [1, 1, 1]]))
    assert set(parts) == {"l1", "spectral"} and float(parts["spectral"].detach()) > 0
    total.backward()
    assert fake.grad is not None and float(fake.grad.abs().sum()) > 0
    assert float(fake.grad[0, 1].abs().sum()) == 0                            # a channel without target: nothing


def test_a_tiny_run_trains_with_both(tmp_path, catalog_db, monkeypatch):
    pytest.importorskip("skimage")
    pytest.importorskip("matplotlib")
    from model import base
    from tests.test_training import run
    calls = []

    def spy(x, strength, p):
        calls.append((tuple(x.shape), strength, p))
        return otf_swap(x, strength, p)
    monkeypatch.setattr(base, "otf_swap", spy)
    out = run(tmp_path, catalog_db, "fourier", "--dataset", "lmc1", arch="unet", aug_otf=1.0, aug_p=1.0,
              loss_l1=1.0, loss_spectral=0.2)
    log = (out / "log.txt").read_text()
    assert "transfer-function swap within the batch" in log and (out / "eval_best" / "metrics.json").exists()
    assert calls and all(c[1:] == (1.0, 1.0) for c in calls)                 # every training step swapped
    header = (out / "metrics.csv").read_text().splitlines()[0]
    assert "loss_rec" in header
