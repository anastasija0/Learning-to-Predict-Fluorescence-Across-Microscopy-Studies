import numpy as np


def pixel_stats(pixels):
    values = np.asarray(pixels).ravel()
    if values.dtype.kind == "u" and values.dtype.itemsize <= 2:
        return histogram_stats(values)
    if values.dtype.kind == "f":
        values = values[np.isfinite(values)]
    if values.size == 0:
        return {}
    as_float = values.astype(np.float64)
    mean, std = float(as_float.mean()), float(as_float.std())
    p1, p2, p50, p99, p99_8 = (float(p) for p in np.percentile(as_float, [1, 2, 50, 99, 99.8]))
    saturated = float((values == np.iinfo(values.dtype).max).mean()) if values.dtype.kind in "ui" else None
    return {"px_min": float(as_float.min()), "px_max": float(as_float.max()), "px_mean": mean, "px_std": std,
            "p1": p1, "p2": p2, "p50": p50, "p99": p99, "p99_8": p99_8,
            "frac_zero": float((values == 0).mean()), "frac_saturated": saturated,
            "norm_variance": std ** 2 / mean if mean > 0 else None}     # sharpness: higher = more in focus


def histogram_stats(values):
    # The same numbers for 8- and 16-bit images, from a histogram of the pixel values: several times faster,
    # and without the float64 copies of the image that slow down many images processed at once
    if values.size == 0:
        return {}
    top = np.iinfo(values.dtype).max
    counts = np.bincount(values, minlength=top + 1)
    present = np.flatnonzero(counts)                      # the values that occur, ascending
    weights = counts[present]
    cumulative, n = np.cumsum(weights), values.size

    def kth(k):                                           # the k-th smallest pixel value (0-based)
        return float(present[np.searchsorted(cumulative, k, side="right")])

    def percentile(q):                                    # numpy's default ('linear') method
        position = q / 100 * (n - 1)
        low = int(position)
        a, b, t = kth(low), kth(min(low + 1, n - 1)), position - low
        return b - (b - a) * (1 - t) if t >= 0.5 else a + (b - a) * t

    as_float = present.astype(np.float64)
    mean = float((as_float * weights).sum() / n)          # exact: the sum is an integer below 2**53
    std = float(np.sqrt((np.square(as_float - mean) * weights).sum() / n))
    return {"px_min": float(present[0]), "px_max": float(present[-1]), "px_mean": mean, "px_std": std,
            "p1": percentile(1), "p2": percentile(2), "p50": percentile(50), "p99": percentile(99),
            "p99_8": percentile(99.8),
            "frac_zero": float(counts[0] / n), "frac_saturated": float(counts[top] / n),
            "norm_variance": std ** 2 / mean if mean > 0 else None}     # sharpness: higher = more in focus
