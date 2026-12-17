from __future__ import annotations

from datetime import datetime, timezone
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sqlite3
import uuid

import numpy as np
import SimpleITK as sitk

from . import APP_VERSION
from .data import read_image, sha256
from .schema import CLASS_MAP, EXCLUDED, MUSCLES, REVIEW_STATES
from .editing import plane_axes
from landmark_workbench.globe_registration import write_registration_image


class SaveConflict(RuntimeError):
    pass


class CorrectionStore:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.database = self.root / "corrections.sqlite"
        with self.transaction() as connection:
            connection.execute("CREATE TABLE IF NOT EXISTS current_case (patient TEXT, modality TEXT, revision INTEGER, relative_dir TEXT, fingerprint TEXT, PRIMARY KEY(patient, modality))")
            connection.execute("CREATE TABLE IF NOT EXISTS revisions (patient TEXT, modality TEXT, revision INTEGER, relative_dir TEXT, saved_at TEXT, PRIMARY KEY(patient, modality, revision))")
            connection.execute("CREATE TABLE IF NOT EXISTS ui_state (key TEXT PRIMARY KEY, value TEXT)")

    def connect(self):
        connection = sqlite3.connect(self.database, timeout=15)
        connection.execute("PRAGMA synchronous=FULL")
        return connection

    @contextmanager
    def transaction(self):
        connection = self.connect()
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def current(self, patient, modality):
        with self.transaction() as connection:
            return connection.execute("SELECT revision, relative_dir, fingerprint FROM current_case WHERE patient=? AND modality=?", (patient, modality)).fetchone()

    def restore(self, case, session):
        row = self.current(case.spec.patient_id, case.spec.modality)
        if row is None:
            return 0
        revision, folder, fingerprint = row
        if fingerprint != case.fingerprint:
            raise SaveConflict("Source volume, draft or transform changed. Previous edits were not restored.")
        path = self.root / folder
        metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
        for filename in ("labels.nii.gz", "edited_voxels.nii.gz"):
            if sha256(path / filename) != metadata["sha256"][filename]:
                raise SaveConflict(f"File verification failed: {path / filename}")
        labels = case.working_array(read_image(path / "labels.nii.gz"))
        edited = case.working_array(read_image(path / "edited_voxels.nii.gz"))
        if not np.isin(labels, [0, *map(int, CLASS_MAP)]).all() or not np.isin(edited, [0, 1]).all():
            raise SaveConflict("Invalid saved label ID.")
        legacy_map = {k: v for k, v in CLASS_MAP.items() if int(k) <= 12}
        upgrading = metadata["class_map"] == legacy_map and metadata["class_map"] != CLASS_MAP
        if metadata["class_map"] != CLASS_MAP and not upgrading:
            raise SaveConflict("Label schema changed. Cannot load previous corrections.")
        if upgrading:
            if np.any(labels > 12):
                raise SaveConflict("Unknown value in the previous label schema.")
            seed = (labels == 0) & (edited == 0) & (case.original >= 13)
            labels[seed] = case.original[seed]
        session.labels = labels
        session.edited = edited
        session.states = {k: metadata["review_states"].get(k, "draft") for k in CLASS_MAP}
        session.approved = metadata["case_approved"]
        session.notes = metadata.get("notes", "")
        anchors = metadata.get("rw_anchor_slices", {})
        if not isinstance(anchors, dict):
            raise SaveConflict("Invalid anchor metadata.")
        for key, digest in anchors.items():
            try:
                view, index, selected = key.split(":")
                valid = (str(int(selected)) in CLASS_MAP and 0 <= int(index) < labels.shape[plane_axes(view)[0]]
                         and isinstance(digest, str) and len(digest) == 64
                         and all(c in "0123456789abcdef" for c in digest))
            except (ValueError, KeyError, AttributeError):
                valid = False
            if not valid:
                raise SaveConflict("Invalid anchor metadata.")
        session.anchors = dict(anchors)
        history = metadata.get("rw_3d_history", {})
        if not isinstance(history, dict):
            raise SaveConflict("Invalid 3D approval record.")
        for selected, record in history.items():
            try:
                bounds = record["range_one_based"]
                valid = (selected in CLASS_MAP and len(bounds) == 2
                         and all(isinstance(i, int) for i in bounds)
                         and 1 <= bounds[0] <= bounds[1] <= labels.shape[plane_axes(record["view"])[0]]
                         and isinstance(record["changed_voxels"], int) and record["changed_voxels"] >= 0
                         and isinstance(record["approved_at_utc"], str))
            except (KeyError, ValueError, TypeError):
                valid = False
            if not valid:
                raise SaveConflict("Invalid 3D approval record.")
        session.volume_history = history
        workflows = metadata.get("rw_workflows", {})
        if not isinstance(workflows, dict):
            raise SaveConflict("Invalid label range.")
        for key, record in workflows.items():
            try:
                view, selected = key.split(":")
                length = labels.shape[plane_axes(view)[0]]
                valid = (selected in CLASS_MAP and isinstance(record["confirmed"], bool)
                         and isinstance(record["start"], int) and isinstance(record["stop"], int)
                         and 0 <= record["start"] <= record["stop"] < length
                         and record.get("status") in ("annotate", "saved")
                         and isinstance(record.get("authored", []), list)
                         and all(isinstance(i, int) and 0 <= i < length for i in record.get("authored", []))
                         and isinstance(record.get("computed_slices", []), list)
                         and all(isinstance(i, int) and 0 <= i < length for i in record.get("computed_slices", []))
                         and isinstance(record.get("erased_voxels", []), list)
                         and all(isinstance(i, int) and 0 <= i < labels.size for i in record.get("erased_voxels", [])))
            except (ValueError, KeyError, TypeError):
                valid = False
            if not valid:
                raise SaveConflict("Invalid label range.")
        session.workflows = workflows
        # Old approved volumes already have an explicit range; retain it on upgrade.
        for selected, record in history.items():
            key = f"{record['view']}:{selected}"
            if key not in session.workflows:
                session.workflows[key] = {"start": record["range_one_based"][0]-1,
                    "stop": record["range_one_based"][1]-1, "confirmed": True,
                    "status": "saved", "authored": []}
        session.dirty = upgrading
        if any(not record.get("initial_draft_policy") for record in history.values()):
            # Legacy history kept only the last solve; recover older MRI-computed ranges too.
            with self.transaction() as connection:
                previous = connection.execute("SELECT relative_dir FROM revisions WHERE patient=? AND modality=? AND revision<=? ORDER BY revision",
                    (case.spec.patient_id, case.spec.modality, revision)).fetchall()
            tracks = {value: {"active": {}, "snapshots": {}} for value in history}
            for (relative,) in previous:
                old = json.loads((self.root / relative / "metadata.json").read_text(encoding="utf-8"))
                if old.get("source_fingerprint") != case.fingerprint:
                    continue
                for value, track in tracks.items():
                    record = old.get("rw_3d_history", {}).get(value)
                    if record is None:
                        track["active"] = {}
                        continue
                    a, b = record["range_one_based"]
                    length = session.labels.shape[plane_axes(record["view"])[0]]
                    if not 1 <= a <= b <= length:
                        raise SaveConflict("Invalid previous MRI range.")
                    stamp = (record["approved_at_utc"], record["view"], a, b)
                    if stamp not in track["snapshots"]:
                        active = {view: set(indices) for view, indices in track["active"].items()}
                        active.setdefault(record["view"], set()).update(range(a-1, b))
                        track["snapshots"][stamp] = active
                    # Reappearance of an older solve means undo/redo: follow that lineage.
                    track["active"] = track["snapshots"][stamp]
            for value, track in tracks.items():
                for view, indices in track["active"].items():
                    workflow = session.workflows.setdefault(f"{view}:{value}", {"start": min(indices),
                        "stop": max(indices), "confirmed": True, "status": "saved", "authored": []})
                    workflow["computed_slices"] = sorted(set(workflow.get("computed_slices", [])) | indices)
        session.discard_completed_initial_drafts()
        return revision

    def save(self, case, session, expected_revision, annotator="default"):
        patient, modality = case.spec.patient_id, case.spec.modality
        if patient in EXCLUDED or modality not in ("T1", "T2"):
            raise ValueError("Invalid correction case")
        if set(session.states) != set(CLASS_MAP) or any(s not in REVIEW_STATES for s in session.states.values()):
            raise ValueError("Invalid review state")
        if session._pending is not None:
            raise ValueError("Finish the current stroke before saving")
        if not np.isin(session.labels, [0, *map(int, CLASS_MAP)]).all():
            raise ValueError("Invalid EOM label value")
        # Store paths cannot be pointed at a source dataset or a source-mask tree.
        for source in (case.spec.mri_path, case.spec.native_masks, case.spec.transform):
            source = Path(source).resolve()
            if self.root == source or self.root in source.parents or source in self.root.parents:
                raise ValueError("Keep the correction folder separate from source data.")
        connection = self.connect()
        try:
            connection.execute("BEGIN IMMEDIATE")
            current = connection.execute("SELECT revision FROM current_case WHERE patient=? AND modality=?", (patient, modality)).fetchone()
            actual_revision = current[0] if current else 0
            if actual_revision != expected_revision:
                raise SaveConflict("Another window saved this case. Reopen to avoid overwriting it.")
            revision = actual_revision + 1
            relative = Path(patient) / modality / "revisions" / f"{revision:06d}_{uuid.uuid4().hex[:8]}"
            folder = self.root / relative
            folder.mkdir(parents=True)
            for name, array in (("labels.nii.gz", session.labels), ("edited_voxels.nii.gz", session.edited)):
                write_registration_image(case.native_image(array), folder / name)
            reference_dir = self.root / patient / modality / "reference"
            reference_dir.mkdir(parents=True, exist_ok=True)
            if not (reference_dir / "ct_eom_original.nii.gz").exists():
                eom = np.where(case.original <= 12, case.original, 0).astype(np.uint8)
                write_registration_image(case.native_image(eom), reference_dir / "ct_eom_original.nii.gz")
            if not (reference_dir / "optic_nerve_initial_draft.nii.gz").exists():
                nerves = np.where(case.original >= 13, case.original, 0).astype(np.uint8)
                write_registration_image(case.native_image(nerves), reference_dir / "optic_nerve_initial_draft.nii.gz")
            saved_at = datetime.now(timezone.utc).isoformat()
            metadata = {"app_version": APP_VERSION, "patient_id": patient, "modality": modality,
                        "revision": revision, "saved_at_utc": saved_at, "annotator_id": annotator,
                        "class_map": CLASS_MAP, "review_states": session.states, "case_approved": session.approved,
                        "ready_as_dense_gold": session.approved and all(session.states[str(m.value)] == "reviewed" for m in MUSCLES),
                        "core_classes_reviewed": session.approved and all(session.states[str(m.value)] == "reviewed" for m in MUSCLES if m.required),
                        "optional_IO_reviewed": all(session.states[str(m.value)] == "reviewed" for m in MUSCLES if m.value in (11, 12)),
                        "optic_nerves_reviewed": all(session.states[str(m.value)] == "reviewed" for m in MUSCLES if m.value in (13, 14)),
                        "notes": session.notes, "rw_anchor_slices": session.anchors,
                        "rw_3d_history": session.volume_history,
                        "rw_workflows": session.workflows,
                        "source_fingerprint": case.fingerprint,
                        "provenance": case.provenance,
                        "edited_voxels_note": "Where approved edits changed voxel values; NOT a full reviewed-background mask",
                        "unreviewed_label_note": "Untouched CT-derived labels remain weak pseudo labels, not MRI ground truth",
                        "sha256": {name: sha256(folder / name) for name in ("labels.nii.gz", "edited_voxels.nii.gz")}}
            (folder / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
            # The database pointer changes only after both masks and metadata exist.
            connection.execute("INSERT INTO revisions VALUES (?,?,?,?,?)", (patient, modality, revision, relative.as_posix(), saved_at))
            connection.execute("INSERT OR REPLACE INTO current_case VALUES (?,?,?,?,?)", (patient, modality, revision, relative.as_posix(), case.fingerprint))
            connection.commit()
            session.dirty = False
            return revision
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def set_ui(self, key, value):
        with self.transaction() as connection:
            connection.execute("INSERT OR REPLACE INTO ui_state VALUES (?,?)", (key, json.dumps(value)))

    def get_ui(self, key, default=None):
        with self.transaction() as connection:
            row = connection.execute("SELECT value FROM ui_state WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else default

    def summary(self):
        with self.transaction() as connection:
            return {(p, m): r for p, m, r in connection.execute("SELECT patient,modality,revision FROM current_case")}
