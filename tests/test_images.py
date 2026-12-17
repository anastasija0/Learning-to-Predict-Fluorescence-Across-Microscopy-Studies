"""Reading and normalising images: partial strip reads, normalising crops, resampling, pixel size."""
import numpy as np
import pytest
import tifffile

from preprocessing import images


@pytest.fixture
def strip_tiff(tmp_path):
    rng = np.random.default_rng(1)
    arr = rng.integers(0, 4096, (203, 150), dtype=np.uint16)   # 203 rows: the last strip is partial
    path = tmp_path / "a.ome.tiff"
    tifffile.imwrite(path, arr, compression="zlib", rowsperstrip=16)
    return path, arr


def test_read_strips_gives_the_requested_rows(strip_tiff):
    path, arr = strip_tiff
    spans = [(0, 3), (40, 72), (190, 203), (100, 101)]
    part = images.read_strips(path, spans)
    for y0, y1 in spans:
        assert np.array_equal(part[y0:y1], arr[y0:y1])


def test_read_strips_declines_tiled_files(tmp_path):
    path = tmp_path / "t.tiff"
    tifffile.imwrite(path, np.zeros((64, 64), np.uint16), tile=(32, 32))
    assert images.read_strips(path, [(0, 10)]) is None


def test_normalising_a_crop_equals_cropping_the_normalised_image(strip_tiff):
    _, arr = strip_tiff
    whole = images.percentile_norm(arr, 1, 99.8)
    lo, hi = images.percentiles(arr, 1, 99.8)
    assert np.array_equal(images.normalize(arr[50:90, 20:70], lo, hi), whole[50:90, 20:70])


def test_load_image_with_stored_percentiles_matches(strip_tiff):
    path, arr = strip_tiff
    stored = images.percentiles(arr, 1, 99.8)
    assert np.array_equal(images.load_image(path, 1, 99.8, stored), images.load_image(path, 1, 99.8))


def test_resample_sizes_and_mean():
    pytest.importorskip("torch")
    a = np.random.default_rng(2).random((100, 80)).astype(np.float32)
    small = images.resample(a, 0.5)
    assert small.shape == (50, 40) and abs(small.mean() - a.mean()) < 1e-3
    assert images.resample(a, size=(130, 90)).shape == (130, 90)
    assert images.resample(a, 1.0).shape == a.shape


def test_pixel_size_from_the_ome_header(tmp_path):
    path = tmp_path / "p.ome.tif"
    tifffile.imwrite(path, np.zeros((8, 8), np.uint16), ome=True,
                     metadata={"PhysicalSizeX": 0.065, "PhysicalSizeXUnit": "µm"})
    assert images.pixel_size_of(str(path)) == pytest.approx(0.065)


# ============================================================================ input background
def vignetted(H=300, W=420, seed=0, corner=False):
    """(raw uint16, lamp, cells): cells (texture around 1, 5% bright spots) under a lamp that falls off by up to 45%
    toward a corner (as the most uneven 2% of LMC2's inputs); corner: also a dark field-stop corner."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:H, :W]
    lamp = 1.0 - 0.4 * (((yy - 0.2 * H) / H) ** 2 + ((xx - 0.3 * W) / W) ** 2)
    cells = 1.0 + 0.3 * (rng.random((H, W)) < 0.05) * rng.random((H, W)) + 0.02 * rng.standard_normal((H, W))
    raw = 3000 * lamp * cells
    if corner:
        raw[(yy / H) ** 2 + (xx / W) ** 2 < 0.05] = 40
    return np.clip(raw, 0, 65535).astype(np.uint16), lamp, cells


def test_a_background_window_is_exactly_the_crop_of_the_whole_background():
    raw = vignetted(97, 203)[0]
    for degree in (0, 2, 3):
        params = images.background_fit(raw, 8, degree)
        assert images.degree_of(params) == degree and params.dtype == np.float64
        whole = images.background_window(params, 97, 203, 0, 0, 97, 203)
        assert whole.dtype == np.float32
        for y, x, h, w in ((0, 0, 48, 48), (13, 101, 48, 70), (49, 155, 48, 48), (96, 202, 1, 1)):
            assert np.array_equal(images.background_window(params, 97, 203, y, x, h, w), whole[y:y + h, x:x + w])


def test_dividing_by_the_background_takes_out_the_lamp_and_keeps_the_cells():
    for corner in (False, True):
        raw, lamp, cells = vignetted(corner=corner)
        flat, (lo, hi), params = images.flattened(raw, 1.0, 99.8, grid=16, degree=2)
        assert (lo, hi) == images.percentiles(flat, 1.0, 99.8)
        lit = raw > 100
        left = lambda a: np.abs((a / cells)[lit] / np.median((a / cells)[lit]) - 1)     # the lamp left in an image
        assert left(raw).max() > 0.35 and left(flat).max() < 0.08 and left(flat).mean() < 0.005, corner
        assert np.corrcoef(flat[lit], cells[lit])[0, 1] > np.corrcoef(raw[lit], cells[lit])[0, 1] + 0.1


def test_a_dark_corner_is_not_blown_up():
    raw = vignetted(corner=True)[0]
    params = images.background_fit(raw, 16, 2)
    bg = images.background_window(params, *raw.shape, 0, 0, *raw.shape)
    assert bg.min() >= np.float32(params[0]) and params[0] > 0
    flat = images.flattened(raw, 1.0, 99.8)[0]
    assert flat[:10, :10].max() < 0.2 * np.median(flat)          # stays dark: divided by the floor at most


def test_a_flat_or_empty_image_is_left_as_it_is():
    flat = images.flattened(np.full((64, 80), 500, np.uint16), 1.0, 99.8)[0]
    assert np.allclose(flat, 1.0, rtol=1e-5)
    zeros = images.flattened(np.zeros((64, 80), np.uint16), 1.0, 99.8)[0]
    assert np.isfinite(zeros).all() and (zeros == 0).all()


def test_load_input_divides_only_with_input_background(strip_tiff):
    from types import SimpleNamespace
    path, arr = strip_tiff
    pair = SimpleNamespace(input=path, input_range=(10.0, 4000.0), target_range=None, overrides=())
    cfg = SimpleNamespace(norm_lo=1.0, norm_hi=99.8, norm_from_catalog=True, input_background="none",
                          input_background_grid=4, input_background_degree=2)
    assert np.array_equal(images.load_input(pair, cfg), images.normalize(arr, 10.0, 4000.0))   # the stored range
    cfg.input_background = "poly"
    flat, prange, _ = images.flattened(arr, 1.0, 99.8, 4, 2)
    assert np.array_equal(images.load_input(pair, cfg), images.normalize(flat, *prange))
