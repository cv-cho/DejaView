"""Export one immutable saved revision per edited, assigned case."""

from datetime import datetime, timezone
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import SimpleITK as sitk

from .bundle import MANIFEST, case_key
from .data import read_image, sha256
from .store import CorrectionStore, SaveConflict


FILES = ("metadata.json", "labels.nii.gz", "edited_voxels.nii.gz")


class NoEdits(ValueError):
    pass


def is_work(meta, edited):
    if (bool(meta.get("notes", "").strip()) or meta["case_approved"]
            or any(v != "draft" for v in meta["review_states"].values())
            or bool(meta.get("rw_3d_history") or meta.get("rw_anchor_slices"))
            or any(v.get("confirmed") or v.get("authored") for v in meta.get("rw_workflows", {}).values())):
        return True
    image = read_image(edited)
    return bool(np.any(sitk.GetArrayViewFromImage(image)))


def export_saved(root, corrections, output=None, *, local_queue=None):
    original = root / MANIFEST
    if original.is_file():
        manifest = json.loads(original.read_text(encoding="utf-8"))
        assigned = {case_key(entry): entry for entry in manifest["cases"]}
        result = {"format": "eom-collab-return-v1", "bundle_id": manifest["bundle_id"],
                  "bundle_manifest_sha256": sha256(original)}
    else:
        if local_queue is None:
            raise ValueError("Export requires an assigned bundle or a local queue.")
        assigned = {(p, m): {} for p, modes in local_queue.items() for m in modes}
        result = {"format": "eom-local-snapshot-v1"}
    if not (corrections / "corrections.sqlite").is_file():
        raise NoEdits("No saved work yet.")
    store = CorrectionStore(corrections)
    # Freeze the pointer list in one read; revision directories never change after commit.
    with store.transaction() as db:
        rows = db.execute("SELECT patient,modality,revision,relative_dir,fingerprint FROM current_case ORDER BY patient,modality").fetchall()
    files, records = {}, []
    for pid, mode, rev, relative, fingerprint in rows:
        entry = assigned.get((pid, mode))
        if entry is None or rev <= entry.get("bundle_seed_revision", 0):
            continue
        folder = store.root / relative
        meta = json.loads((folder / FILES[0]).read_text(encoding="utf-8"))
        if (fingerprint != entry.get("source_fingerprint", fingerprint)
                or (meta["patient_id"], meta["modality"], meta["revision"], meta["source_fingerprint"])
                != (pid, mode, rev, fingerprint)):
            raise SaveConflict(f"Revision mismatch: {pid}/{mode}")
        if not is_work(meta, folder / FILES[2]):
            # A deliberate undo/reset to the draft is also a result if prior edits existed.
            with store.transaction() as db:
                previous = db.execute("SELECT relative_dir FROM revisions WHERE patient=? AND modality=? AND revision<? ORDER BY revision DESC",
                                      (pid, mode, rev)).fetchall()
            if not any(is_work(json.loads((store.root / rel / FILES[0]).read_text(encoding="utf-8")),
                               store.root / rel / FILES[2]) for rel, in previous):
                continue
        checks = {name: sha256(folder / name) for name in FILES}
        if any(checks[name] != meta["sha256"][name] for name in FILES[1:]):
            raise SaveConflict(f"Mask verification failed: {pid}/{mode}")
        records.append({"patient_id": pid, "modality": mode, "revision": rev, "sha256": checks})
        files.update({f"cases/{pid}/{mode}/{name}": folder / name for name in FILES})
    if not records:
        raise NoEdits("No edits to export. Unchanged drafts are excluded.")
    result["cases"] = records
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    prefix = "EOM_Mac_results" if original.is_file() else "EOM_local_results"
    output = Path(output) if output is not None else corrections / "returns" / f"{prefix}_{stamp}.zip"
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    partial = output.with_suffix(".part")
    with ZipFile(partial, "x", ZIP_DEFLATED) as archive:
        archive.writestr("return_manifest.json" if original.is_file() else "snapshot_manifest.json",
                         json.dumps(result, indent=2))
        for name, path in files.items():
            archive.write(path, name)
    with ZipFile(partial) as archive:
        if archive.testzip() is not None:
            raise SaveConflict("Could not verify the ZIP archive.")
    partial.replace(output)
    output.with_suffix(".zip.sha256").write_text(f"{sha256(output)}  {output.name}\n", encoding="ascii")
    return output, records
