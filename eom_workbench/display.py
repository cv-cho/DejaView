"""Intensity windows used only for visualization."""

import numpy as np

from .editing import plane_axes


def display_limits(array):
    finite = array[np.isfinite(array) & (array != 0)]
    return tuple(np.percentile(finite, [.5, 99.5])) if finite.size else (0., 1.)


def orbit_display_limits(array, spacing_xyz, view, center_zyx):
    center = np.clip(np.rint(center_zyx).astype(int), 0, np.asarray(array.shape) - 1)
    radius = np.ceil(18. / np.asarray(spacing_xyz)[::-1]).astype(int)
    radius[plane_axes(view)[0]] = 2
    bounds = tuple(slice(max(0, p - r), p + r + 1) for p, r in zip(center, radius))
    crop = array[bounds]
    samples = crop[np.isfinite(crop) & (crop != 0)]
    if samples.size < 32:
        return None
    low, high = np.percentile(samples, [2., 98.])
    return (float(low), float(high)) if high - low > 1e-6 else None
