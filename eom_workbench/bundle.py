"""Portable, native-grid work items with content checks and no original DICOM."""

from collections import Counter
import json
import re

import numpy as np
import SimpleITK as sitk

from .data import CaseData, CaseSpec, read_image, same_grid, sha256
from .schema import CLASS_MAP, EXCLUDED, geometry


MANIFEST = "eom_collab.json"
VOLUMES = ("mri.nii.gz", "initial_labels.nii.gz", "valid.nii.gz", "nerve_reference.nii.gz")
HEX256 = re.compile(r"[a-f0-9]{64}")


def case_key(entry):
    pid, modality = entry["patient_id"], entry["modality"]
    if (not re.fullmatch(r"[0-9]{1,12}", pid) or pid in EXCLUDED or modality not in ("T1", "T2")
            or entry["split"] != "train"):
        raise ValueError("Work item must be an eligible training case")
    return pid, modality


def build_bundle_queue(root):
    manifest = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    if manifest.get("format") != "eom-collab-v1":
        raise ValueError("Unsupported EOM bundle format")
    queue, counts = {}, Counter()
    for entry in manifest["cases"]:
        pid, modality = case_key(entry)
        base = root / "bundle_data" / pid / modality
        if (set(entry["sha256"]) != set(VOLUMES)
                or not all(HEX256.fullmatch(x) for x in (*entry["sha256"].values(), entry["source_fingerprint"]))):
            raise ValueError(f"Incomplete or invalid data hashes: {pid}/{modality}")
        if any(not (base / name).is_file() or not (base / name).resolve().is_relative_to(root.resolve())
               for name in VOLUMES):
            raise ValueError(f"Bundle is incomplete: {pid}/{modality}")
        row = {"patient_id": pid, "split": "train", "mri_series_uid": entry["mri_series_uid"],
               "mri_series_description": entry["sequence"]}
        spec = CaseSpec(pid, modality, row, base / VOLUMES[0], base, root / MANIFEST, base / VOLUMES[1],
                        base / VOLUMES[2], bundle_entry=entry)
        if modality in queue.setdefault(pid, {}):
            raise ValueError(f"Duplicate case: {pid}/{modality}")
        queue[pid][modality] = spec
        counts[modality] += 1
    return queue, {"policy": "Assigned, training-only work items", "bundle_id": manifest["bundle_id"],
                   "patients": len(queue), "T1_cases": counts["T1"], "T2_cases": counts["T2"], "skipped": []}


def load_bundle_case(spec):
    entry = spec.bundle_entry
    for name, digest in entry["sha256"].items():
        if sha256(spec.native_masks / name) != digest:
            raise ValueError(f"Bundle volume checksum mismatch: {spec.key}/{name}")
    native = read_image(spec.mri_path, sitk.sitkFloat32)
    if native.GetDimension() != 3 or not np.isfinite(sitk.GetArrayViewFromImage(native)).all():
        raise ValueError("Invalid bundled MRI")
    working = sitk.DICOMOrient(native, "LPS")
    arrays = []
    for name in VOLUMES[1:]:
        mask = read_image(spec.native_masks / name)
        if not same_grid(mask, native):
            raise ValueError(f"Bundle geometry mismatch: {spec.key}/{name}")
        allowed = [0, *map(int, CLASS_MAP)] if name == VOLUMES[1] else [0, 1]
        if not np.isin(sitk.GetArrayViewFromImage(mask), allowed).all():
            raise ValueError(f"Unexpected mask values: {spec.key}/{name}")
        arrays.append(sitk.GetArrayFromImage(sitk.DICOMOrient(sitk.Cast(mask, sitk.sitkUInt8), "LPS")))
    original, valid, nerve = arrays
    provenance = {"patient_id": spec.patient_id, "modality": spec.modality, "sequence": entry["sequence"],
                  "native_geometry": geometry(native), "display_geometry": geometry(working),
                  "nerve_note": entry["nerve_note"], "nerve_source": "Bundled reference",
                  "source": "Frozen native-grid bundle",
                  "MRI_intensity": entry["mri_intensity"], "packaged_sha256": entry["sha256"]}
    return CaseData(spec, native, working, original, valid > 0, nerve > 0, provenance,
                    entry["source_fingerprint"], entry["initial_overlap_voxels"])
