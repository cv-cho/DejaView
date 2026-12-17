"""Read-only T2 contrast volumes aligned to the current native MRI grid."""

from __future__ import annotations

import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import SimpleITK as sitk

from .data import same_grid, scalar_image


CACHE_ROOT = "outputs/eom_t2_dixon_display_reference"
PHASE_LABELS = {"W": "W water", "F": "F fat"}


def image_geometry(image):
    return {"size_xyz": list(image.GetSize()), "spacing_xyz": list(image.GetSpacing()),
            "origin_lps": list(image.GetOrigin()), "direction": list(image.GetDirection())}


def reference_entry(project, spec):
    uid = spec.row.get("mri_series_uid")
    if spec.modality != "T2" or not uid:
        return None
    for phase in ("W", "F"):
        path = spec.mri_path.with_name(f"t2_{phase.lower()}.nii.gz")
        if path.is_file():
            return phase, path
    cache = Path(project) / CACHE_ROOT
    try:
        manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
        entry = manifest["patients"].get(spec.patient_id)
        if not entry or entry.get("phase") not in PHASE_LABELS or entry.get("base_uid") != uid:
            return None
        path = cache / f"{spec.patient_id}.npz"
        return (entry["phase"], path) if path.is_file() else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def read_reference(entry, case):
    phase, path = entry
    if path.name.endswith(".nii.gz"):
        ref = scalar_image(path)
        if not same_grid(ref, case.native):
            raise ValueError("Dixon reference must match the native T2 grid.")
        return sitk.GetArrayFromImage(sitk.DICOMOrient(ref, "LPS"))
    try:
        with np.load(path, allow_pickle=False) as cache:
            header = json.loads(cache["header"].item())
            image_array = cache["image"]
    except (BadZipFile, EOFError) as error:
        raise ValueError("Cannot read Dixon reference.") from error
    expected = (case.spec.patient_id, case.spec.row["mri_series_uid"], phase)
    if (header["patient_id"], header["base_uid"], header["phase"]) != expected:
        raise ValueError("Dixon case or series mismatch.")
    geometry = image_geometry(case.native)
    if (header["size_xyz"] != geometry["size_xyz"] or image_array.shape != tuple(reversed(geometry["size_xyz"]))
            or any(not np.allclose(header[key], geometry[key], atol=1e-4, rtol=0)
                   for key in ("spacing_xyz", "origin_lps", "direction"))):
        raise ValueError("Dixon reference geometry differs from IN.")
    if not np.isfinite(image_array).all():
        raise ValueError("Invalid Dixon intensities.")
    image = sitk.GetImageFromArray(image_array)
    image.CopyInformation(case.native)
    oriented = sitk.DICOMOrient(image, "LPS")
    if not same_grid(oriented, case.working_image):
        raise ValueError("Dixon display and editing grids differ.")
    return sitk.GetArrayFromImage(oriented)
