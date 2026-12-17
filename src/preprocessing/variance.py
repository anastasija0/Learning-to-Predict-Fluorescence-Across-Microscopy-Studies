"""Full-image target variance, cached separately from the read-only LMDB."""
import hashlib
import os
import tempfile
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter
from preprocessing.images import normalize


def variance_map(image, radius):
    a = np.asarray(image, dtype=np.float64)
    m = uniform_filter(a, size=2 * radius + 1)
    v = np.maximum(uniform_filter(a * a, size=2 * radius + 1) - m * m, 0)
    return np.clip(v / max(np.percentile(v, 99.8), 1e-8), 0, 1).astype(np.float32)


def foreground_mask(image, radius=25):
    from scipy.ndimage import binary_opening, binary_closing, binary_fill_holes
    from skimage.filters import threshold_otsu
    v = np.sqrt(variance_map(image, radius))
    if np.ptp(v) == 0:
        return np.zeros_like(v)
    yy, xx = np.ogrid[-2:3, -2:3]
    disk = xx**2 + yy**2 <= 4
    mask = binary_opening(v > threshold_otsu(v), structure=disk)
    return binary_fill_holes(binary_closing(mask, structure=disk)).astype(np.float32)

def lmsf(image, radius=25, threshold=0.5):
    """Multiscale local mean suppression."""
    a = np.asarray(image, dtype=np.float32)
    radii = sorted({max(1, radius // 5), max(1, radius // 2), radius, 2 * radius, 4 * radius})
    foreground = np.ones(a.shape, dtype=bool)
    ones = np.ones_like(a)
    for r in radii:
        size = 2 * r + 1
        local_sum = uniform_filter(a, size=size, mode="constant", cval=0)
        valid_fraction = uniform_filter(ones, size=size, mode="constant", cval=0)
        mean = local_sum / np.maximum(valid_fraction, 1e-8)
        foreground &= a >= threshold * mean
    return np.where(foreground, a, 0).astype(np.float32)


class VarianceCache:
    def __init__(self, directory, radius, method="variance", threshold=0.5):
        self.directory = Path(directory)
        self.radius = radius
        self.method, self.threshold = method, threshold

    def get(self, store, fid, channel, shape, bounds, source_id=None):
        # Include store identity, normalization and radius in the cache key.
        key = repr((str(Path(store.path).resolve()), fid, channel, source_id, tuple(shape), tuple(bounds),
                    self.radius, self.method, self.threshold, 'v4'))
        path = self.directory / (hashlib.sha256(key.encode()).hexdigest() + '.npy')
        if not path.exists():
            self.directory.mkdir(parents=True, exist_ok=True)
            raw = store.read(fid, [channel], 0, 0, *map(int, shape))[0]
            a = normalize(raw, *bounds)
            v = (foreground_mask(a, self.radius) if self.method == "mask" else
                 lmsf(a, self.radius, self.threshold) if self.method == "lmsf" else variance_map(a, self.radius))
            fd, tmp = tempfile.mkstemp(dir=self.directory, suffix='.npy')
            try:
                with os.fdopen(fd, 'wb') as f:
                    np.save(f, v, allow_pickle=False)
                os.replace(tmp, path)
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)
        return np.load(path, mmap_mode='r', allow_pickle=False)
