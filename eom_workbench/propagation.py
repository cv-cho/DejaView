"""MRI-driven, cropped 3D RW candidates from explicitly confirmed slice masks."""
from __future__ import annotations

from dataclasses import dataclass
import warnings

import numpy as np
from scipy.ndimage import binary_erosion, center_of_mass, distance_transform_edt, label, shift
from skimage.segmentation import random_walker

from .editing import plane, plane_axes, plane_to_zyx


MAX_ROI_VOXELS = 400_000


@dataclass
class VolumeProblem:
    image: np.ndarray
    labels: np.ndarray
    spacing_zyx: tuple
    region: tuple
    view: str
    start: int
    stop: int
    selected: int
    anchors: tuple
    beta: float
    old_voxels: int
    margin_mm: float = 4.
    cross_planes: tuple = ()
    exclusions: np.ndarray | None = None
    discarded_initial_indices: np.ndarray | None = None


@dataclass
class VolumeResult:
    mask: np.ndarray
    region: tuple
    view: str
    start: int
    stop: int
    selected: int
    anchors: tuple
    touches_boundary: bool
    extrapolated_slices: int
    old_voxels: int
    notes: str
    solver: str = "cg_j"
    beta: float = 130.
    margin_mm: float = 4.
    manual_edited: bool = False
    auto_applied: bool = False
    requires_review: bool = False
    quality_notes: tuple = ()
    hard_constraints: np.ndarray | None = None
    discarded_initial_indices: np.ndarray | None = None

    def change_summary(self, labels):
        axis = plane_axes(self.view)[0]
        slab = [slice(None)] * 3
        slab[axis] = slice(self.start, self.stop + 1)
        old = np.argwhere(labels[tuple(slab)] == self.selected)
        old[:, axis] += self.start
        new = np.argwhere(self.mask) + np.asarray([s.start for s in self.region])
        changed = np.setxor1d(np.ravel_multi_index(old.T, labels.shape),
                              np.ravel_multi_index(new.T, labels.shape), assume_unique=True)
        if self.discarded_initial_indices is not None:
            changed = np.union1d(changed, self.discarded_initial_indices)
        slices, counts = np.unique(np.unravel_index(changed, labels.shape)[axis], return_counts=True)
        return int(changed.size), {int(i): int(n) for i, n in zip(slices, counts)}

    def plane_mask(self, shape, view, index):
        axis = plane_axes(view)[0]
        # A cropped candidate is embedded only into the requested 2D preview.
        row_axis, col_axis = plane_axes(view)[1:]
        result = np.zeros((shape[row_axis], shape[col_axis]), bool)
        if self.region[axis].start <= index < self.region[axis].stop:
            local_index = index - self.region[axis].start
            data = plane(self.mask, view, local_index)
            rows = self.region[row_axis]
            if view != "Axial":
                rows = slice(shape[row_axis] - rows.stop, shape[row_axis] - rows.start)
            result[rows, self.region[col_axis]] = data
        return result

    def discarded_initial_plane(self, shape, view, index):
        _, row, col = plane_axes(view)
        result = np.zeros((shape[row], shape[col]), bool)
        if self.discarded_initial_indices is not None and len(self.discarded_initial_indices):
            coords = np.asarray(np.unravel_index(self.discarded_initial_indices, shape))
            coords = coords[:, coords[plane_axes(view)[0]] == index]
            rr = coords[row] if view == "Axial" else shape[row]-1-coords[row]
            result[rr, coords[col]] = True
        return result


def prepare_volume(image, session, view, selected, start, stop, margin_mm=4., beta=130.):
    image = np.asarray(image)
    axis = plane_axes(view)[0]
    if (image.ndim != 3 or image.shape != session.labels.shape
            or not 0 <= start <= stop < image.shape[axis] or not 1 <= margin_mm <= 15
            or not 0 < beta <= 3000):
        raise ValueError("Check the image, range and search margin.")
    states = {i: valid for i, valid in session.anchor_slices(view, selected).items() if start <= i <= stop}
    if any(not valid for valid in states.values()):
        raise ValueError("Anchor changed. Review the MRI, then update or remove the anchor.")
    anchors = tuple(sorted(states))
    points = []
    nonempty = []
    for index in anchors:
        rr, cc = np.where(plane(session.labels, view, index) == selected)
        if rr.size:
            nonempty.append(index)
            points.append(np.asarray(plane_to_zyx(view, index, rr, cc, image.shape)).T)
    if len(nonempty) < 2:
        raise ValueError("At least two nonempty anchor slices for the same label are required in range.")
    for key in session.anchors:
        direction, index, value = key.split(":")
        if int(value) != selected or direction == view:
            continue
        rr, cc = np.where(plane(session.labels, direction, int(index)) == selected)
        cross_points = np.asarray(plane_to_zyx(direction, int(index), rr, cc, image.shape)).T
        cross_points = cross_points[(cross_points[:, axis] >= start) & (cross_points[:, axis] <= stop)]
        if len(cross_points):
            points.append(cross_points)
    spacing = np.asarray(session.spacing_xyz[::-1], dtype=float)
    if not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError("Physical voxel spacing is required.")
    points = np.concatenate(points)
    margin = np.ceil(margin_mm / spacing).astype(int)
    low = np.maximum(points.min(axis=0) - margin, 0)
    high = np.minimum(points.max(axis=0) + margin + 1, image.shape)
    low[axis], high[axis] = start, stop + 1
    if int(np.prod(high - low)) > MAX_ROI_VOXELS:
        raise ValueError("Search region too large. Split the range or refine wide anchors (limit: 400k voxels).")
    region = tuple(slice(int(a), int(b)) for a, b in zip(low, high))
    slab = [slice(None)] * 3
    slab[axis] = slice(start, stop + 1)
    cross_planes = []
    for key in session.anchors:
        direction, index, value = key.split(":")
        cross_axis = plane_axes(direction)[0]
        if int(value) == selected and direction != view and low[cross_axis] <= int(index) < high[cross_axis]:
            cross_planes.append((direction, int(index)-int(low[cross_axis])))
    exclusions = np.zeros(tuple(high-low), bool)
    for key, record in session.workflows.items():
        if int(key.split(":")[1]) != selected or not record.get("erased_voxels"):
            continue
        coords = np.asarray(np.unravel_index(record["erased_voxels"], image.shape)).T
        coords = coords[np.all((coords >= low) & (coords < high), axis=1)] - low
        if len(coords):
            exclusions[tuple(coords.T)] = True
    # A later explicit addition wins over an earlier eraser stroke from another view.
    exclusions &= session.labels[region] != selected
    discarded = session.initial_draft_indices(selected)
    positions = np.unravel_index(discarded, image.shape)[axis]
    discarded = discarded[(positions < start) | (positions > stop)]
    return VolumeProblem(np.array(image[region], dtype=np.float32, copy=True),
                         session.labels[region].copy(), tuple(spacing), region, view,
                         start, stop, selected, anchors, beta,
                         int(np.count_nonzero(session.labels[tuple(slab)] == selected)), float(margin_mm),
                         tuple(cross_planes), exclusions, discarded)


def interpolated_support(problem):
    """Centroid-aligned signed-distance interpolation, in physical in-plane mm."""
    axis, row, col = plane_axes(problem.view)
    spacing = np.asarray(problem.spacing_zyx)[[row, col]]
    indices = [i-problem.start for i in problem.anchors]
    masks = [plane(problem.labels, problem.view, i) == problem.selected for i in indices]
    floor = -float(np.linalg.norm(np.asarray(masks[0].shape)*spacing))
    fields, centers = [], []
    for mask in masks:
        fields.append(distance_transform_edt(mask, sampling=spacing) - distance_transform_edt(~mask, sampling=spacing)
                      if mask.any() else np.full(mask.shape, floor))
        centers.append(np.asarray(center_of_mass(mask)) if mask.any() else None)
    support = np.zeros(problem.labels.shape, bool)
    cores = np.zeros_like(support)
    for index in range(problem.labels.shape[axis]):
        right = int(np.searchsorted(indices, index, side="right"))
        lo, hi = max(0, right-1), min(len(indices)-1, right)
        alpha = 0. if lo == hi else (index-indices[lo])/(indices[hi]-indices[lo])
        left, other = fields[lo], fields[hi]
        if centers[lo] is not None and centers[hi] is not None:
            center = (1-alpha)*centers[lo]+alpha*centers[hi]
            left = shift(left, center-centers[lo], order=1, mode="constant", cval=floor, prefilter=False)
            other = shift(other, center-centers[hi], order=1, mode="constant", cval=floor, prefilter=False)
        elif centers[lo] is None or centers[hi] is None:
            # Empty endpoint tapers the nearest nonempty contour instead of inventing a center.
            if centers[lo] is None and centers[hi] is not None:
                left = fields[hi] - float(np.max(fields[hi]))*2
            elif centers[hi] is None and centers[lo] is not None:
                other = fields[lo] - float(np.max(fields[lo]))*2
        field = (1-alpha)*left + alpha*other
        plane(support, problem.view, index)[:] = field >= -min(2., problem.margin_mm)
        # Small interior guides prevent RW from dropping an entire unclicked slice.
        core = plane(cores, problem.view, index)
        if np.max(field) > 0:
            core[:] = field >= max(float(np.min(spacing))*.75, float(np.max(field))*.6)
    return support, cores


def solve_volume(problem):
    raw, labels = problem.image, problem.labels
    domain = np.isfinite(raw)
    if not np.any(domain):
        raise ValueError("No usable MRI intensities in this region.")
    lower, upper = np.percentile(raw[domain], [.5, 99.5])
    data = np.clip((np.where(domain, raw, lower) - lower) / max(float(upper-lower), 1e-8), 0, 1)
    if float(np.std(data[domain])) < 1e-8:
        raise ValueError("Insufficient contrast in the 3D search region.")
    markers = np.full(raw.shape, -1, np.int32)
    markers[domain] = 0
    protected = (labels != 0) & (labels != problem.selected)
    markers[domain & protected] = 1
    axis = plane_axes(problem.view)[0]
    lateral_rim = np.zeros(raw.shape, bool)
    for dim in range(3):
        if dim != axis:
            for index in (0, raw.shape[dim]-1):
                edge = [slice(None)] * 3
                edge[dim] = index
                lateral_rim[tuple(edge)] = True
    markers[domain & lateral_rim] = 1
    support, cores = interpolated_support(problem)
    markers[domain & ~support] = 1
    markers[domain & cores & ~protected & ~lateral_rim] = 2
    for index in problem.anchors:
        local = index - problem.start
        target = plane(markers, problem.view, local)
        finite = plane(domain, problem.view, local)
        foreground = plane(labels, problem.view, local) == problem.selected
        if np.any(foreground & ~finite):
            raise ValueError("Invalid MRI intensities inside the anchor.")
        target[finite] = 1
        target[foreground] = 2
    for direction, local in problem.cross_planes:
        target = plane(markers, direction, local)
        finite = plane(domain, direction, local)
        foreground = plane(labels, direction, local) == problem.selected
        target[finite] = 1
        target[foreground] = 2
    if problem.exclusions is not None:
        markers[domain & problem.exclusions] = 1
    seeds = markers == 2
    components, _ = label(domain)
    reachable = np.unique(components[seeds])
    domain &= np.isin(components, reachable[reachable > 0])
    markers[~domain] = -1
    if not np.any(markers == 1):
        raise ValueError("No background seeds. Check contours and range.")
    candidate, solver = markers == 2, "seed_only"
    unknown = int(np.count_nonzero(markers == 0))
    if unknown:
        # A direct fallback is bounded to small systems; large 3D LU can exhaust RAM.
        fallback = ("bf", 1e-6) if unknown <= 12_000 else ("cg_j", 1e-8)
        for mode, tolerance in (("cg_j", 1e-6), fallback):
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                candidate = random_walker(data, markers, beta=problem.beta, mode=mode, tol=tolerance,
                                          spacing=problem.spacing_zyx, prob_tol=1e-2) == 2
            failed = any("convergence" in str(w.message).lower() or "probability" in str(w.message).lower()
                         for w in caught)
            if not failed:
                solver = mode
                break
        else:
            raise ValueError("Solver did not converge. Split the range or add intermediate anchors.")
    candidate &= domain & ~protected
    components, _ = label(candidate)
    connected = np.unique(components[seeds])
    candidate &= np.isin(components, connected[connected > 0])
    for index in problem.anchors:
        local = index - problem.start
        plane(candidate, problem.view, local)[:] = plane(labels, problem.view, local) == problem.selected
    for direction, local in problem.cross_planes:
        plane(candidate, direction, local)[:] = plane(labels, direction, local) == problem.selected
    if problem.exclusions is not None:
        candidate[problem.exclusions] = False
    inner_rim = ~binary_erosion(~lateral_rim, border_value=1)
    touches = bool(np.any(candidate & inner_rim))
    extrapolated = sum(i < min(problem.anchors) or i > max(problem.anchors)
                       for i in range(problem.start, problem.stop + 1))
    notes = "Preview: shape interpolation and MRI edges. Anchors, cross-views, erasures and other labels protected."
    if touches:
        notes += " Near search limit. Refine anchors and check for clipping."
    if extrapolated:
        notes += f" Inspect {extrapolated} extrapolated slices outside the anchors."
    counts = np.asarray([np.count_nonzero(plane(candidate, problem.view, i)) for i in range(raw.shape[axis])])
    first, last = min(problem.anchors)-problem.start, max(problem.anchors)-problem.start
    empty_inside = any(counts[i] == 0 and np.any(counts[:i]) and np.any(counts[i+1:]) for i in range(first, last+1))
    quality = []
    if empty_inside:
        quality.append("Gap between anchors. Add a point on the empty slice.")
    gap = max(np.diff(problem.anchors))*problem.spacing_zyx[axis] if len(problem.anchors) > 1 else 0
    if gap > max(6., 2*problem.spacing_zyx[axis]):
        quality.append(f"Largest anchor gap: {gap:.1f} mm. Check intermediate slices and add points.")
    if touches:
        quality.append("Review and approve candidates near search limits.")
    sparse_change = False
    inplane_spacing = np.asarray(problem.spacing_zyx)[list(plane_axes(problem.view)[1:])]
    for a, b in zip(problem.anchors, problem.anchors[1:]):
        if (b-a)*problem.spacing_zyx[axis] <= max(6., 2*problem.spacing_zyx[axis]):
            continue
        mask_a = plane(labels, problem.view, a-problem.start) == problem.selected
        mask_b = plane(labels, problem.view, b-problem.start) == problem.selected
        area_a, area_b = int(mask_a.sum()), int(mask_b.sum())
        if area_a and area_b:
            displacement = np.linalg.norm((np.asarray(center_of_mass(mask_a))-center_of_mass(mask_b))*inplane_spacing)
            sparse_change |= displacement > 1.5 or max(area_a, area_b)/min(area_a, area_b) > 1.7
        else:
            sparse_change |= bool(area_a or area_b)
    if sparse_change:
        quality.append("Large changes in size or position. Inspect intermediate slices before approving.")
    result = VolumeResult(candidate, problem.region, problem.view, problem.start, problem.stop,
                        problem.selected, problem.anchors, touches, extrapolated,
                        problem.old_voxels, notes, solver, problem.beta, problem.margin_mm)
    result.requires_review = bool(empty_inside or touches or sparse_change)
    result.quality_notes = tuple(quality)
    hard = np.zeros(raw.shape, bool)
    for index in problem.anchors:
        plane(hard, problem.view, index-problem.start)[:] = True
    for direction, local in problem.cross_planes:
        plane(hard, direction, local)[:] = True
    if problem.exclusions is not None:
        hard |= problem.exclusions
    result.hard_constraints = hard
    result.discarded_initial_indices = problem.discarded_initial_indices
    return result
