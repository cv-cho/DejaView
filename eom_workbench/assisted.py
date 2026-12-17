"""Local, prompt-conditioned 2D candidates; never writes annotation labels."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import binary_erosion, binary_propagation, label
from skimage.segmentation import random_walker


@dataclass
class SelectionResult:
    mask: np.ndarray
    roi: np.ndarray
    touches_boundary: bool
    notes: str
    manual_edited: bool = False


def effective_prompts(prompts):
    unique = {}
    for row, col, include in prompts:
        point = (int(row), int(col))
        unique.pop(point, None)
        unique[point] = bool(include)
    return [(r, c, include) for (r, c), include in unique.items()]


def pixel_segment(first, last):
    """Include intermediate image pixels even when Qt coalesces mouse moves."""
    steps = max(abs(a - b) for a, b in zip(first, last))
    return [tuple(p) for p in np.rint(np.linspace(first, last, steps + 1)).astype(int)]


def extend_region(image, spacing_rc, prompts, base_mask, *, radius_mm=10., beta=130., blocked=None, excluded=None):
    """Grow local RW candidates without replacing an already corrected mask."""
    image = np.asarray(image)
    spacing = np.asarray(spacing_rc, dtype=float)
    base = np.asarray(base_mask, dtype=bool)
    if (image.ndim != 2 or min(image.shape) < 2 or base.shape != image.shape or spacing.shape != (2,)
            or not np.isfinite(spacing).all() or np.any(spacing <= 0)
            or not 0 < radius_mm <= 30 or not 0 < beta <= 3000):
        raise ValueError("Check the existing mask, image and selection settings.")
    protected = np.zeros(image.shape, bool) if blocked is None else np.asarray(blocked, dtype=bool)
    erased = np.zeros(image.shape, bool) if excluded is None else np.asarray(excluded, dtype=bool)
    if protected.shape != image.shape or erased.shape != image.shape:
        raise ValueError("Protected region has the wrong size.")
    protected = protected | ~np.isfinite(image)
    points = effective_prompts(prompts)
    for r, c, include in points:
        if not 0 <= r < image.shape[0] or not 0 <= c < image.shape[1]:
            raise ValueError("Click inside the image.")
        if include and protected[r, c]:
            raise ValueError("Protected or invalid position. Choose a new inclusion point.")
    # Only an inclusion explicitly inside an erased patch can reopen that local patch.
    reopened = np.zeros(image.shape, bool)
    if any(include and erased[r, c] for r, c, include in points):
        components, _ = label(erased & ~protected, structure=np.ones((3, 3), bool))
        rr, cc = np.ogrid[:image.shape[0], :image.shape[1]]
        for r, c, include in points:
            if include and components[r, c]:
                local = ((rr-r)*spacing[0])**2 + ((cc-c)*spacing[1])**2 <= radius_mm**2
                reopened |= (components == components[r, c]) & local
    protected |= erased & ~reopened
    positive = [(r, c) for r, c, include in points if include]
    if not positive and not np.any(base):
        raise ValueError("Click inside the region to add.")
    mask = base.copy() & ~protected
    roi = np.zeros(image.shape, bool)
    touches = False
    # Each new inclusion gets a bounded local solve, including clicks beyond the first ROI.
    for anchor in positive:
        if roi[anchor]:
            continue
        local = [(r, c, include) for r, c, include in points
                 if np.sum(((np.asarray((r, c))-anchor)*spacing)**2) <= radius_mm**2]
        local = [(anchor[0], anchor[1], True)] + [p for p in local if p[:2] != anchor]
        result = select_region(image, spacing, local, radius_mm=radius_mm, beta=beta, blocked=protected)
        mask |= result.mask
        roi |= result.roi
        touches |= result.touches_boundary
    note = "Adding locally. Existing edits retained. E to erase."
    if np.any(mask & erased):
        note += " · Restored a directly selected erased region"
    if touches:
        note += " · At search boundary. Add another point or refine manually."
    return SelectionResult(mask, roi, touches, note)


def select_region(image, spacing_rc, prompts, method="walker", radius_mm=10.,
                  beta=130., blocked=None, base_mask=None, excluded=None):
    if base_mask is not None:
        if method != "walker":
            raise ValueError("Check selection settings.")
        return extend_region(image, spacing_rc, prompts, base_mask, radius_mm=radius_mm,
                             beta=beta, blocked=blocked, excluded=excluded)
    image = np.asarray(image)
    spacing = np.asarray(spacing_rc, dtype=float)
    if (image.ndim != 2 or min(image.shape) < 2 or spacing.shape != (2,)
            or not np.isfinite(spacing).all() or np.any(spacing <= 0)):
        raise ValueError("A valid 2D image and spacing in mm are required.")
    if method != "walker" or not 0 < radius_mm <= 30 or not 0 < beta <= 3000:
        raise ValueError("Check selection settings.")
    if blocked is None:
        blocked = np.zeros(image.shape, dtype=bool)
    if np.shape(blocked) != image.shape:
        raise ValueError("Protected region does not match the image.")
    # The last click wins when the same voxel is included and excluded again.
    unique = {}
    for row, col, include in effective_prompts(prompts):
        point = (row, col)
        if not (0 <= point[0] < image.shape[0] and 0 <= point[1] < image.shape[1]):
            raise ValueError("Place inclusion and exclusion points inside the image.")
        unique[point] = bool(include)
    positives = [p for p, include in unique.items() if include]
    if not positives:
        raise ValueError("Click inside the structure.")
    anchor = np.asarray(positives[0])
    half = np.ceil(radius_mm / spacing).astype(int)
    low = np.maximum(anchor - half, 0)
    high = np.minimum(anchor + half + 1, image.shape)
    region = tuple(slice(int(a), int(b)) for a, b in zip(low, high))
    if int(np.prod(high - low)) > 65536:
        raise ValueError("Search area too large. Reduce the radius.")
    raw = np.asarray(image[region], dtype=np.float32)
    rr, cc = np.indices(raw.shape)
    circle = (((rr + low[0] - anchor[0]) * spacing[0])**2
              + ((cc + low[1] - anchor[1]) * spacing[1])**2 <= radius_mm**2)
    domain = circle & np.isfinite(raw) & ~np.asarray(blocked[region], dtype=bool)
    local_positive = [tuple(np.asarray(p) - low) for p in positives]
    local_negative = []
    for point, include in unique.items():
        local = np.asarray(point) - low
        in_box = np.all(local >= 0) and np.all(local < raw.shape)
        if not in_box or not circle[tuple(local)]:
            raise ValueError("Click outside search radius. Increase it or undo the last click.")
        if include and not domain[tuple(local)]:
            raise ValueError("Invalid point or protected muscle. Choose another inclusion point.")
        if not include and domain[tuple(local)]:
            local_negative.append(tuple(local))
    samples = raw[domain]
    lower, upper = np.percentile(samples, [.5, 99.5])
    safe = np.where(np.isfinite(raw), raw, lower)
    normalized = np.clip((safe - lower) / max(float(upper - lower), 1e-8), 0, 1)
    if float(np.std(normalized[domain])) < 1e-8:
        raise ValueError("Insufficient contrast. Increase the radius or use the brush.")
    seeds = np.zeros(raw.shape, dtype=bool)
    for p in local_positive:
        seeds[p] = True
    # Remove isolated protected islands with no foreground seed before solving.
    components, _ = label(domain)
    connected = np.unique(components[seeds])
    domain &= np.isin(components, connected[connected > 0])
    markers = np.full(raw.shape, -1, dtype=np.int32)
    markers[domain] = 0
    markers[domain & ~binary_erosion(domain)] = 1
    for p in local_negative:
        if domain[p]:
            markers[p] = 1
    markers[seeds] = 2
    if np.any(markers == 0) and np.any(markers == 1):
        candidate = random_walker(normalized, markers, beta=beta, mode="bf", spacing=tuple(spacing)) == 2
    else:
        candidate = domain & (markers != 1)
    candidate &= domain
    # Keep only components reached by an inclusion click.
    components, _ = label(candidate)
    foreground = np.unique(components[seeds])
    candidate &= np.isin(components, foreground[foreground > 0])
    boundary = circle & ~binary_erosion(circle)
    touches = bool(np.any(candidate & boundary))
    # The solver fixes its rim as background. Also inspect its inner rim and
    # similar-intensity evidence, which can reveal an artificially truncated ROI.
    touches |= bool(np.any(candidate & circle & ~binary_erosion(circle, iterations=2)))
    for p in local_positive:
        if touches:
            break
        seed = np.zeros(raw.shape, dtype=bool)
        seed[p] = True
        similar = domain & (np.abs(normalized - normalized[p]) <= .08)
        touches |= bool(np.any(binary_propagation(seed, mask=similar) & boundary))
    mask = np.zeros(image.shape, dtype=bool)
    roi = np.zeros(image.shape, dtype=bool)
    mask[region], roi[region] = candidate, circle
    notes = "Selection reaches the search boundary. Check for clipping or spillover." if touches else "Preview only. Mask unchanged."
    if upper <= lower:
        notes = "Low contrast. Inspect boundaries manually."
    return SelectionResult(mask, roi, touches, notes)
