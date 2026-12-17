from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from datetime import datetime, timezone
from copy import deepcopy

import numpy as np
from matplotlib.path import Path as PolygonPath
from scipy.ndimage import binary_fill_holes, label as connected_components

from .schema import BY_ID, MUSCLES


def plane(array, view, index):
    if view == "Axial":
        return array[index, :, :]
    if view == "Coronal":
        return array[:, index, :][::-1, :]
    if view == "Sagittal":
        return array[:, :, index][::-1, :]
    raise ValueError(view)


def plane_axes(view):
    return {"Axial": (0, 1, 2), "Coronal": (1, 0, 2), "Sagittal": (2, 0, 1)}[view]


def plane_spacing(spacing_xyz, view):
    _, row_axis, col_axis = plane_axes(view)
    spacing = np.asarray(spacing_xyz)[::-1]
    return float(spacing[row_axis]), float(spacing[col_axis])


def plane_to_zyx(view, index, rows, cols, shape):
    rows, cols = np.broadcast_arrays(rows, cols)
    fixed = np.full(rows.shape, index)
    if view == "Axial":
        return fixed, rows, cols
    if view == "Coronal":
        return shape[0] - 1 - rows, fixed, cols
    if view == "Sagittal":
        return shape[0] - 1 - rows, cols, fixed
    raise ValueError(view)


def zyx_to_plane(view, zyx, shape):
    fixed, row_axis, col_axis = plane_axes(view)
    row = zyx[row_axis] if view == "Axial" else shape[row_axis] - 1 - zyx[row_axis]
    return zyx[fixed], row, zyx[col_axis]


def anchor_key(view, index, selected):
    return f"{view}:{int(index)}:{int(selected)}"


class PolygonConflict(ValueError):
    def __init__(self, message, mask):
        super().__init__(message)
        self.mask = mask


def optic_side_reference(initial_labels, image):
    # Displacements along patient LPS x, not screen x or the field-of-view midpoint.
    axis = (np.asarray(image.GetDirection()[:3]) * image.GetSpacing())[::-1]
    centers = []
    for value in (13, 14):
        coords = np.nonzero(initial_labels == value)
        if len(coords[0]) < 20:
            return None
        centers.append(float(np.asarray([q.mean() for q in coords]) @ axis))
    left, right = centers
    if left - right < 20:
        return None
    return axis, (left + right) / 2, (left - right) * .2


def anchor_digest(labels, view, index, selected):
    mask = plane(labels, view, index) == selected
    return sha256(str(mask.shape).encode("ascii") + np.packbits(mask).tobytes()).hexdigest()


def move_destinations(labels, points, delta_zyx, selected, overwrite=False):
    destinations = points + np.asarray(delta_zyx, dtype=int)
    if np.any(destinations < 0) or np.any(destinations >= labels.shape):
        raise ValueError("Move would clip the mask. Reduce the offset.")
    values = labels[tuple(destinations.T)]
    if not overwrite and np.any((values != 0) & (values != selected)):
        raise ValueError("Move would overlap another muscle. Refine the contour first.")
    occupied = destinations[values == selected]
    if len(occupied) and not np.isin(np.ravel_multi_index(occupied.T, labels.shape),
                                    np.ravel_multi_index(points.T, labels.shape)).all():
        raise ValueError("Overlap with another component. Reduce the offset or move the entire label.")
    return destinations


@dataclass
class Command:
    indices: np.ndarray
    before: np.ndarray
    after: np.ndarray
    reviewed_before: np.ndarray
    reviewed_after: np.ndarray
    states_before: dict
    states_after: dict
    approved_before: bool
    anchors_before: dict
    anchors_after: dict
    history_before: dict
    history_after: dict
    workflows_before: dict
    workflows_after: dict

    @property
    def nbytes(self):
        return sum(a.nbytes for a in (self.indices, self.before, self.after, self.reviewed_before, self.reviewed_after))


class EditSession:
    def __init__(self, labels, spacing_xyz):
        self.labels = np.array(labels, dtype=np.uint8, copy=True)
        self.initial_labels = np.array(labels, dtype=np.uint8, copy=True)
        self.initial_labels.setflags(write=False)
        self.edited = np.zeros_like(self.labels, dtype=np.uint8)
        self.spacing_xyz = tuple(spacing_xyz)
        self.states = {str(m.value): "draft" for m in MUSCLES}
        self.approved = False
        self.notes = ""
        self.anchors = {}
        self.volume_history = {}
        self.workflows = {}
        self.generation = 0
        self.undo_stack, self.redo_stack = [], []
        self.dirty = False
        self._pending = None
        self._states_before = None
        self._approved_before = None

    def begin(self):
        if self._pending is not None:
            raise RuntimeError("An edit is already in progress")
        self._pending = {}
        self._states_before = dict(self.states)
        self._approved_before = self.approved
        self._anchors_before = dict(self.anchors)
        self._history_before = deepcopy(self.volume_history)
        self._workflows_before = deepcopy(self.workflows)

    def assign(self, indices, values):
        if self._pending is None:
            raise RuntimeError("begin() must precede assignment")
        indices = np.asarray(indices, dtype=np.int64).reshape(-1)
        values = np.broadcast_to(values, indices.shape).astype(np.uint8)
        if not np.isin(values, [0, *BY_ID]).all():
            raise ValueError("Unknown label ID")
        before = self.labels.ravel()[indices]
        changed = before != values
        indices, values, before = indices[changed], values[changed], before[changed]
        flat, edited = self.labels.ravel(), self.edited.ravel()
        for index, value in zip(indices.tolist(), before.tolist()):
            if index not in self._pending:
                self._pending[index] = (value, int(edited[index]))
        flat[indices], edited[indices] = values, 1
        if indices.size:
            affected = set(np.concatenate([before, values]).tolist()) - {0}
            for value in affected:
                self.states[str(value)] = "in_progress"
            for key, workflow in self.workflows.items():
                if int(key.split(":")[1]) in affected:
                    workflow["status"] = "annotate"
            self.approved = False

    def finish(self, *, preserve_explicit_flags=False):
        if self._pending is None:
            return False
        labels, edited = self.labels.ravel(), self.edited.ravel()
        changed = {index: values for index, values in self._pending.items()
                   if int(labels[index]) != values[0]
                   or (preserve_explicit_flags and int(edited[index]) != values[1])}
        for index, (_, reviewed) in self._pending.items():
            if index not in changed:
                edited[index] = reviewed
        anchors_changed = self.anchors != self._anchors_before
        history_changed = self.volume_history != self._history_before
        workflows_changed = self.workflows != self._workflows_before
        if not changed and not preserve_explicit_flags:
            self.states = dict(self._states_before)
            self.approved = self._approved_before
        state_changed = self.states != self._states_before or self.approved != self._approved_before
        modified = bool(changed or anchors_changed or history_changed or workflows_changed or state_changed)
        if modified:
            indices = np.fromiter(changed, dtype=np.int64)
            command = Command(indices, np.asarray([changed[i][0] for i in changed], dtype=np.uint8),
                              labels[indices].copy(),
                              np.asarray([changed[i][1] for i in changed], dtype=np.uint8),
                              edited[indices].copy(),
                              self._states_before, dict(self.states), self._approved_before,
                              self._anchors_before, dict(self.anchors),
                              self._history_before, deepcopy(self.volume_history),
                              self._workflows_before, deepcopy(self.workflows))
            self.undo_stack.append(command)
            self.redo_stack.clear()
            while len(self.undo_stack) > 1 and (len(self.undo_stack) > 60 or sum(c.nbytes for c in self.undo_stack) > 128 * 1024**2):
                self.undo_stack.pop(0)
            self.dirty = True
            self.generation += 1
        else:
            for index, (_, reviewed) in self._pending.items():
                self.edited.ravel()[index] = reviewed
            self.states = self._states_before
            self.approved = self._approved_before
        self._pending = None
        return modified

    def cancel(self):
        if self._pending is not None:
            for index, (value, edited) in self._pending.items():
                self.labels.ravel()[index], self.edited.ravel()[index] = value, edited
            self.states = self._states_before
            self.approved = self._approved_before
            self.anchors = self._anchors_before
            self.volume_history = self._history_before
            self.workflows = self._workflows_before
            self._pending = None

    def mark_anchor(self, view, index, selected, remove=False):
        if selected not in BY_ID or not 0 <= index < self.labels.shape[plane_axes(view)[0]]:
            raise ValueError("Check the anchor label and location.")
        self.begin()
        key = anchor_key(view, index, selected)
        if remove:
            self.anchors.pop(key, None)
        else:
            self.anchors[key] = anchor_digest(self.labels, view, index, selected)
        workflow = self.workflows.get(f"{view}:{selected}")
        if workflow is not None:
            workflow["status"] = "annotate"
            if remove:
                workflow["authored"] = [i for i in workflow.get("authored", []) if i != index]
        return self.finish()

    def set_range(self, view, selected, start, stop):
        if selected not in BY_ID or not 0 <= start <= stop < self.labels.shape[plane_axes(view)[0]]:
            raise ValueError("Check the first and last slice.")
        self.begin()
        key = f"{view}:{selected}"
        record = self.workflows.setdefault(key, {"authored": []})
        if (record.get("start"), record.get("stop"), record.get("confirmed")) != (start, stop, True):
            record.update(start=int(start), stop=int(stop), confirmed=True, status="annotate")
        return self.finish()

    def record_authored(self, view, index, selected, register=False):
        key = f"{view}:{selected}"
        record = self.workflows.setdefault(key, {"start": index, "stop": index, "confirmed": False})
        record["authored"] = sorted(set(record.get("authored", [])) | {int(index)})
        record["status"] = "annotate"
        if register:
            self.anchors[anchor_key(view, index, selected)] = anchor_digest(self.labels, view, index, selected)

    def refresh_latest_anchors(self, view, selected, start, stop):
        """Refresh only explicitly edited/registered planes, never untouched CT drafts."""
        indices = set(self.anchor_slices(view, selected))
        indices.update(self.workflows.get(f"{view}:{selected}", {}).get("authored", []))
        self.begin()
        for index in sorted(indices):
            if start <= index <= stop:
                self.anchors[anchor_key(view, index, selected)] = anchor_digest(self.labels, view, index, selected)
        return self.finish()

    def anchor_slices(self, view, selected):
        result = {}
        for key, digest in self.anchors.items():
            direction, index, value = key.split(":")
            if direction == view and int(value) == selected:
                index = int(index)
                result[index] = digest == anchor_digest(self.labels, view, index, selected)
        return result

    def erased_plane(self, view, index, selected):
        _, row, col = plane_axes(view)
        result = np.zeros((self.labels.shape[row], self.labels.shape[col]), bool)
        fixed = plane_axes(view)[0]
        for key, record in self.workflows.items():
            if int(key.split(":")[1]) != selected or not record.get("erased_voxels"):
                continue
            points = np.asarray(np.unravel_index(record["erased_voxels"], self.labels.shape)).T
            points = points[points[:, fixed] == index]
            rows = points[:, row] if view == "Axial" else self.labels.shape[row]-1-points[:, row]
            result[rows, points[:, col]] = True
        return result

    def update_erased(self, view, index, selected, indices, erase):
        """Keep explicit brush exclusions in native voxel coordinates and the undo transaction."""
        if self._pending is None:
            raise RuntimeError("begin() must precede brush exclusions")
        indices = np.asarray(indices, dtype=np.int64)
        if not indices.size:
            return
        if erase:
            record = self.workflows.setdefault(f"{view}:{selected}", {
                "start": index, "stop": index, "confirmed": False, "status": "annotate", "authored": []})
            record["erased_voxels"] = np.union1d(record.get("erased_voxels", []), indices).astype(np.int64).tolist()
        else:
            for key, record in self.workflows.items():
                if int(key.split(":")[1]) == selected and record.get("erased_voxels"):
                    record["erased_voxels"] = np.setdiff1d(record["erased_voxels"], indices).tolist()

    def brush(self, view, index, row, col, radius_mm, selected, erase=False, overwrite=False, track_constraints=False):
        if selected not in BY_ID or radius_mm <= 0:
            raise ValueError("Invalid brush settings")
        target = plane(self.labels, view, index)
        sr, sc = plane_spacing(self.spacing_xyz, view)
        first_r, last_r = max(0, int(np.floor(row - radius_mm / sr))), min(target.shape[0], int(np.ceil(row + radius_mm / sr)) + 1)
        first_c, last_c = max(0, int(np.floor(col - radius_mm / sc))), min(target.shape[1], int(np.ceil(col + radius_mm / sc)) + 1)
        if first_r >= last_r or first_c >= last_c:
            return
        rr, cc = np.mgrid[first_r:last_r, first_c:last_c]
        inside = ((rr - row) * sr)**2 + ((cc - col) * sc)**2 <= radius_mm**2
        current = target[first_r:last_r, first_c:last_c]
        if track_constraints:
            constraint = inside & ((current == 0) | (current == selected)) if erase else inside & (
                np.ones_like(inside) if overwrite else ((current == 0) | (current == selected)))
            er, ec = rr[constraint], cc[constraint]
            self.update_erased(view, index, selected,
                np.ravel_multi_index(plane_to_zyx(view, index, er, ec, self.labels.shape), self.labels.shape), erase)
        allowed = current == selected if erase else (np.ones_like(inside) if overwrite else ((current == 0) | (current == selected)))
        rr, cc = rr[inside & allowed], cc[inside & allowed]
        indices = np.ravel_multi_index(plane_to_zyx(view, index, rr, cc, self.labels.shape), self.labels.shape)
        self.assign(indices, 0 if erase else selected)

    def segment(self, view, index, first, last, radius_mm, selected, erase=False, overwrite=False, track_constraints=False):
        sr, sc = plane_spacing(self.spacing_xyz, view)
        distance = np.linalg.norm((np.asarray(last) - first) * [sr, sc])
        count = max(1, int(np.ceil(distance / max(.1, radius_mm * .45))))
        for position in np.linspace(first, last, count + 1):
            self.brush(view, index, *position, radius_mm, selected, erase, overwrite, track_constraints)

    def polygon(self, view, index, vertices, selected, overwrite=False, register=False, *, replace=False,
                side_reference=None):
        if len(vertices) < 3:
            return False
        target = plane(self.labels, view, index)
        vertices = np.asarray(vertices, dtype=float)
        r, c = (vertices - vertices[0]).T
        signed_area2 = np.sum(c * np.roll(r, -1) - r * np.roll(c, -1))
        if abs(signed_area2) < 1e-8:
            raise ValueError("Place at least three vertices enclosing a nonzero area.")
        if signed_area2 < 0:  # Include edge pixels for either drawing direction.
            vertices = vertices[::-1]
        low = np.maximum(0, np.floor(vertices.min(axis=0)).astype(int))
        high = np.minimum(target.shape, np.ceil(vertices.max(axis=0)).astype(int) + 1)
        rr, cc = np.mgrid[low[0]:high[0], low[1]:high[1]]
        inside = PolygonPath(vertices[:, ::-1]).contains_points(np.column_stack([cc.ravel(), rr.ravel()]), radius=1e-7).reshape(rr.shape)
        if replace:
            candidate = np.zeros(target.shape, dtype=bool)
            candidate[low[0]:high[0], low[1]:high[1]] = inside
            occupied = candidate & (target != 0) & (target != selected)
            issues = []
            if side_reference is not None and selected in (13, 14) and inside.any():
                axis, middle, margin = side_reference
                center = plane_to_zyx(view, index, rr[inside].mean(), cc[inside].mean(), self.labels.shape)
                offset = (np.asarray(center) @ axis - middle) * (1 if selected == 13 else -1)
                if offset < -margin:
                    other_side = "R" if selected == 13 else "L"
                    issues.append(f"Selected {BY_ID[selected].title}, but the polygon center is on the patient’s {other_side} side relative to the initial nerve references.")
            if occupied.any() and not overwrite:
                values, counts = np.unique(target[occupied], return_counts=True)
                desc = ", ".join(f"{BY_ID[v].title} {n} px" for v, n in zip(values, counts))
                issues.append("Overlapping labels: " + desc + ".")
            if issues:
                raise PolygonConflict(" ".join(issues) + " Mask unchanged. Right-click to edit or Esc to cancel and verify laterality.", occupied)
            return self.replace_selection(view, index, candidate, selected, overwrite, register=register)
        current = target[low[0]:high[0], low[1]:high[1]]
        inside &= True if overwrite else ((current == 0) | (current == selected))
        indices = np.ravel_multi_index(plane_to_zyx(view, index, rr[inside], cc[inside], self.labels.shape), self.labels.shape)
        self.begin()
        self.assign(indices, selected)
        if register:
            self.record_authored(view, index, selected, register=True)
        return self.finish()

    def move_points(self, selected, seed_zyx=None):
        if selected not in BY_ID:
            raise ValueError("Choose a label to move.")
        if seed_zyx is not None:
            seed = np.asarray(seed_zyx, dtype=int)
            if (seed.shape != (3,) or np.any(seed < 0) or np.any(seed >= self.labels.shape)
                    or self.labels[tuple(seed)] != selected):
                raise ValueError("Click inside the colored mask.")
        points = np.argwhere(self.labels == selected)
        if seed_zyx is None:
            return points
        low, high = points.min(axis=0), points.max(axis=0) + 1
        region = tuple(slice(int(a), int(b)) for a, b in zip(low, high))
        # Label only this muscle's bounding box; diagonal neighbors also connect in 3D.
        components, _ = connected_components(self.labels[region] == selected, structure=np.ones((3, 3, 3), dtype=bool))
        component = components[tuple(seed - low)]
        return np.argwhere(components == component) + low

    def move(self, selected, delta_zyx, overwrite=False, *, seed_zyx=None):
        points = self.move_points(selected, seed_zyx)
        if not len(points):
            return False
        destinations = move_destinations(self.labels, points, delta_zyx, selected, overwrite)
        old = np.ravel_multi_index(points.T, self.labels.shape)
        new = np.ravel_multi_index(destinations.T, self.labels.shape)
        self.begin()
        self.assign(old, 0)
        self.assign(new, selected)
        return self.finish()

    def fill_holes(self, view, index, selected, register=False):
        target = plane(self.labels, view, index)
        inside = binary_fill_holes(target == selected) & (target == 0)
        rr, cc = np.where(inside)
        indices = np.ravel_multi_index(plane_to_zyx(view, index, rr, cc, self.labels.shape), self.labels.shape)
        self.begin()
        self.assign(indices, selected)
        if register:
            self.record_authored(view, index, selected, register=True)
        return self.finish()

    def clear_slice(self, view, index, selected, register=False):
        rr, cc = np.where(plane(self.labels, view, index) == selected)
        indices = np.ravel_multi_index(plane_to_zyx(view, index, rr, cc, self.labels.shape), self.labels.shape)
        self.begin()
        self.assign(indices, 0)
        if register:
            self.record_authored(view, index, selected, register=True)
        return self.finish()

    def replace_selection(self, view, index, candidate, selected, overwrite=False, allow_empty=False, register=False):
        target = plane(self.labels, view, index)
        if np.shape(candidate) != target.shape or selected not in BY_ID:
            raise ValueError("Check the candidate region, label and slice.")
        candidate = np.asarray(candidate, dtype=bool)
        allowed = (target == 0) | (target == selected) | bool(overwrite)
        rr, cc = np.where(candidate & allowed)
        if not len(rr) and not (allow_empty and not np.any(candidate)):
            raise ValueError("No valid replacement. Use Clear label on this slice to remove it.")
        old_r, old_c = np.where(target == selected)
        old = np.ravel_multi_index(plane_to_zyx(view, index, old_r, old_c, self.labels.shape), self.labels.shape)
        new = np.ravel_multi_index(plane_to_zyx(view, index, rr, cc, self.labels.shape), self.labels.shape)
        self.begin()
        try:
            self.assign(old, 0)
            self.assign(new, selected)
            self.update_erased(view, index, selected, new, erase=False)
            self.record_authored(view, index, selected, register=register)
            return self.finish()
        except Exception:
            self.cancel()
            raise

    def undo(self):
        if not self.undo_stack:
            return False
        command = self.undo_stack.pop()
        self.labels.ravel()[command.indices] = command.before
        self.edited.ravel()[command.indices] = command.reviewed_before
        self.states = dict(command.states_before)
        self.approved = command.approved_before
        self.anchors = dict(command.anchors_before)
        self.volume_history = deepcopy(command.history_before)
        self.workflows = deepcopy(command.workflows_before)
        self.redo_stack.append(command)
        self.dirty = True
        self.generation += 1
        return True

    def redo(self):
        if not self.redo_stack:
            return False
        command = self.redo_stack.pop()
        self.labels.ravel()[command.indices] = command.after
        self.edited.ravel()[command.indices] = command.reviewed_after
        self.states = dict(command.states_after)
        self.anchors = dict(command.anchors_after)
        self.volume_history = deepcopy(command.history_after)
        self.workflows = deepcopy(command.workflows_after)
        self.approved = False
        self.undo_stack.append(command)
        self.dirty = True
        self.generation += 1
        return True

    def reset_label(self, selected):
        """Restore one label's initial draft without overwriting other classes."""
        if selected not in BY_ID:
            raise ValueError("Check the label to reset.")
        self.begin()
        try:
            current, initial, edited = self.labels.ravel(), self.initial_labels.ravel(), self.edited.ravel()
            belongs = (current == selected) | ((current == 0) & (initial == selected))
            indices = np.flatnonzero(belongs & ((current != initial) | (edited > 0)))
            for index in indices.tolist():
                self._pending[index] = (int(current[index]), int(edited[index]))
            current[indices] = np.where(initial[indices] == selected, selected, 0)
            edited[indices] = 0
            value = str(selected)
            self.states[value] = "draft"
            self.anchors = {key: record for key, record in self.anchors.items() if key.rsplit(":", 1)[-1] != value}
            self.workflows = {key: record for key, record in self.workflows.items() if key.rsplit(":", 1)[-1] != value}
            self.volume_history.pop(value, None)
            if (indices.size or self.states != self._states_before or self.anchors != self._anchors_before
                    or self.workflows != self._workflows_before or self.volume_history != self._history_before):
                self.approved = False
            return self.finish(preserve_explicit_flags=True)
        except Exception:
            self.cancel()
            raise

    def initial_draft_indices(self, selected):
        """Untouched initial foreground not supported by an explicit MRI edit/solve."""
        indices = np.flatnonzero((self.labels == selected) & (self.initial_labels == selected) & (self.edited == 0))
        if not len(indices):
            return indices
        coords = np.asarray(np.unravel_index(indices, self.labels.shape))
        trusted = np.zeros(len(indices), bool)
        for key in self.anchors:
            view, index, value = key.split(":")
            if int(value) == selected:
                trusted |= coords[plane_axes(view)[0]] == int(index)
        for key, record in self.workflows.items():
            view, value = key.split(":")
            if int(value) == selected:
                planes = record.get("authored", []) + record.get("computed_slices", [])
                trusted |= np.isin(coords[plane_axes(view)[0]], planes)
        history = self.volume_history.get(str(selected))
        if history:
            low, high = history["range_one_based"]
            positions = coords[plane_axes(history["view"])[0]]
            trusted |= (positions >= low-1) & (positions < high)
        return indices[~trusted]

    def record_computed_range(self, view, selected, start, stop):
        key = f"{view}:{selected}"
        workflow = self.workflows.setdefault(key, {"start": start, "stop": stop,
            "confirmed": True, "status": "saved", "authored": []})
        workflow["computed_slices"] = sorted(set(workflow.get("computed_slices", [])) | set(range(start, stop+1)))

    def _discard_initial_draft(self, selected):
        indices = self.initial_draft_indices(selected)
        saved = [key for key, value in self.workflows.items()
                 if int(key.split(":")[1]) == selected and value.get("status") == "saved"]
        self.assign(indices, 0)
        for key in saved:
            self.workflows[key]["status"] = "saved"
        history = self.volume_history[str(selected)]
        history["initial_draft_policy"] = "discard_unreviewed_initial_foreground_after_mri_3d"
        history["discarded_initial_draft_voxels"] = history.get("discarded_initial_draft_voxels", 0) + int(len(indices))
        return len(indices)

    def discard_completed_initial_drafts(self):
        if not self.volume_history:
            return False
        self.begin()
        try:
            for value in self.volume_history:
                self._discard_initial_draft(int(value))
            return self.finish()
        except Exception:
            self.cancel()
            raise

    def replace_volume(self, result):
        axis = plane_axes(result.view)[0]
        if (result.selected not in BY_ID or not 0 <= result.start <= result.stop < self.labels.shape[axis]
                or len(result.region) != 3):
            raise ValueError("Check the 3D preview range.")
        for length, section in zip(self.labels.shape, result.region):
            if section.step not in (None, 1) or not 0 <= section.start < section.stop <= length:
                raise ValueError("3D preview exceeds the image bounds.")
        if (result.region[axis].start != result.start or result.region[axis].stop != result.stop + 1
                or result.mask.shape != self.labels[result.region].shape or not np.any(result.mask)):
            raise ValueError("Invalid 3D preview size or contents.")
        local = self.labels[result.region]
        if np.any(result.mask & (local != 0) & (local != result.selected)):
            raise ValueError("Cannot apply a 3D candidate over another label.")
        # Replace the selected class throughout the requested slab, not just its ROI.
        slab = [slice(None)] * 3
        slab[axis] = slice(result.start, result.stop + 1)
        old_points = np.argwhere(self.labels[tuple(slab)] == result.selected)
        old_points[:, axis] += result.start
        new_points = np.argwhere(result.mask) + np.asarray([s.start for s in result.region])
        old = np.ravel_multi_index(old_points.T, self.labels.shape)
        new = np.ravel_multi_index(new_points.T, self.labels.shape)
        changed_voxels, changed_slices = result.change_summary(self.labels)
        discarded_before = self.volume_history.get(str(result.selected), {}).get("discarded_initial_draft_voxels", 0)
        self.begin()
        try:
            self.assign(old, 0)
            self.assign(new, result.selected)
            # Preserve earlier MRI-computed ranges during local recomputations.
            previous = self.volume_history.get(str(result.selected))
            if previous:
                a, b = previous["range_one_based"]
                self.record_computed_range(previous["view"], result.selected, a-1, b-1)
            self.record_computed_range(result.view, result.selected, result.start, result.stop)
            self.volume_history[str(result.selected)] = {
                "approved_at_utc": datetime.now(timezone.utc).isoformat(),
                "view": result.view, "range_one_based": [result.start + 1, result.stop + 1],
                "anchor_slices_one_based": [i + 1 for i in result.anchors],
                "changed_voxels": changed_voxels,
                "changed_slices_one_based": [i + 1 for i in sorted(changed_slices)],
                "solver": result.solver,
                "settings": {"beta": result.beta, "margin_mm": result.margin_mm},
                "preview_manually_edited": result.manual_edited,
                "application_mode": "automatic" if result.auto_applied else "approved_preview",
                "method": "centroid_aligned_distance_support_and_3d_random_walker",
                "quality_notes": list(result.quality_notes),
                "discarded_initial_draft_voxels": discarded_before,
            }
            self._discard_initial_draft(result.selected)
            key = f"{result.view}:{result.selected}"
            workflow = self.workflows.setdefault(key, {"authored": []})
            workflow.update(start=result.start, stop=result.stop, confirmed=True, status="saved")
            return self.finish()
        except Exception:
            self.cancel()
            raise
