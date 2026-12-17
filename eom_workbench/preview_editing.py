"""Brush only an unapproved RW candidate, in native display-plane coordinates."""
from __future__ import annotations

import numpy as np

from .editing import plane, plane_axes, plane_spacing


def paint_preview(mask, view, index, shape, spacing_xyz, first, last, radius_mm, erase,
                  region=None, protected=None):
    sr, sc = plane_spacing(spacing_xyz, view)
    offset = np.zeros(2)
    if region is None:
        target = mask
        blocked = protected
    else:
        fixed, row, col = plane_axes(view)
        if not region[fixed].start <= index < region[fixed].stop:
            return
        target = plane(mask, view, index-region[fixed].start)
        blocked = plane(protected, view, index-region[fixed].start) if protected is not None else None
        offset[:] = (shape[row]-region[row].stop if view != "Axial" else region[row].start,
                     region[col].start)
    distance = np.linalg.norm((np.asarray(last)-first) * [sr, sc])
    count = max(1, int(np.ceil(distance / max(.1, radius_mm*.45))))
    for position in np.linspace(first, last, count+1):
        row, col = position-offset
        low_r, high_r = max(0, int(np.floor(row-radius_mm/sr))), min(target.shape[0], int(np.ceil(row+radius_mm/sr))+1)
        low_c, high_c = max(0, int(np.floor(col-radius_mm/sc))), min(target.shape[1], int(np.ceil(col+radius_mm/sc))+1)
        if low_r >= high_r or low_c >= high_c:
            continue
        rr, cc = np.mgrid[low_r:high_r, low_c:high_c]
        inside = ((rr-row)*sr)**2 + ((cc-col)*sc)**2 <= radius_mm**2
        if blocked is not None:
            inside &= ~blocked[low_r:high_r, low_c:high_c]
        target[rr[inside], cc[inside]] = not erase
