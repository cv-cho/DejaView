"""Summarize a saved MRI revision, without counting unedited draft masks."""

import numpy as np

from .editing import plane, plane_axes
from .schema import MUSCLES


TRACKED = frozenset(m.value for m in MUSCLES if m.required or m.key.endswith("_ON"))
RESOLVED = frozenset(("volume", "reviewed", "outside_fov"))


def worked_slice_labels(session, view, index):
    """Return current-plane MRI work only, including edits made in other planes."""
    labels = plane(session.labels, view, index)
    result = np.where(plane(session.edited, view, index) != 0, labels, 0)
    planes = {}
    for key, record in session.workflows.items():
        direction, value = key.split(":")
        slices = planes.setdefault((direction, int(value)), set())
        slices.update(record.get("authored", ()))
        slices.update(record.get("computed_slices", ()))
    for key in session.anchors:
        direction, i, value = key.split(":")
        planes.setdefault((direction, int(value)), set()).add(int(i))
    for value, history in session.volume_history.items():
        low, high = history["range_one_based"]
        planes.setdefault((history["view"], int(value)), set()).update(range(low - 1, high))
    for (direction, value), slices in planes.items():
        if not slices or (direction == view and index not in slices):
            continue
        if direction == view:
            result[labels == value] = value
        else:
            # Broadcast one axis without allocating a volume; plane() handles row flips.
            axis = plane_axes(direction)[0]
            flags = np.zeros(session.labels.shape[axis], bool)
            flags[list(slices)] = True
            shape = [1, 1, 1]
            shape[axis] = flags.size
            covered = plane(np.broadcast_to(flags.reshape(shape), session.labels.shape), view, index)
            result[covered & (labels == value)] = value
    for key, state in session.states.items():
        if state == "reviewed":
            value = int(key)
            result[labels == value] = value
    return result


def saved_label_status(session, revision):
    if not revision:
        return {}
    counts = np.bincount(session.labels.ravel(), minlength=len(MUSCLES) + 1)
    result = {}
    for muscle in MUSCLES:
        value = muscle.value
        key = str(value)
        state = session.states[key]
        if state in ("uncertain", "outside_fov"):
            result[value] = state
        elif state == "reviewed" and counts[value]:
            result[value] = "reviewed"
        elif key in session.volume_history and counts[value]:
            result[value] = "volume"
        elif state != "draft":
            result[value] = "edited"
        else:
            result[value] = "draft"
    return result
