from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import SimpleITK as sitk

from landmark_workbench.volume import read_spatial_image
from .schema import CLASS_MAP, geometry


def read_image(path, pixel_type=None):
    image = read_spatial_image(path)
    return sitk.Cast(image, pixel_type) if pixel_type is not None else image


def same_grid(a, b):
    return a.GetSize() == b.GetSize() and all(np.allclose(x, y, atol=1e-4, rtol=0) for x, y in (
        (a.GetSpacing(), b.GetSpacing()), (a.GetOrigin(), b.GetOrigin()), (a.GetDirection(), b.GetDirection())))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class CaseSpec:
    patient_id: str
    modality: str
    row: dict
    mri_path: Path
    native_masks: Path
    source_record: Path
    transform: Path
    valid_path: Path
    reference_t2_row: dict | None = None
    bundle_entry: dict | None = None

    @property
    def key(self):
        return f"{self.patient_id}/{self.modality}"


@dataclass
class CaseData:
    spec: CaseSpec
    native: sitk.Image
    working_image: sitk.Image
    original: np.ndarray
    valid: np.ndarray
    nerve: np.ndarray
    provenance: dict
    fingerprint: str
    conflicts: int

    def native_image(self, array):
        image = sitk.GetImageFromArray(np.asarray(array, dtype=np.uint8))
        image.CopyInformation(self.working_image)
        orientation = sitk.DICOMOrientImageFilter.GetOrientationFromDirectionCosines(self.native.GetDirection())
        restored = sitk.DICOMOrient(image, orientation)
        if not same_grid(restored, self.native):
            raise ValueError("Lossless orientation round-trip did not preserve native MRI geometry")
        restored.CopyInformation(self.native)
        return restored

    def working_array(self, image):
        if not same_grid(image, self.native):
            raise ValueError("Saved correction has a different native MRI grid")
        oriented = sitk.DICOMOrient(image, "LPS")
        if not same_grid(oriented, self.working_image):
            raise ValueError("Correction orientation mismatch")
        return sitk.GetArrayFromImage(oriented)


def load_case(root, spec):
    if spec.bundle_entry is not None:
        from .bundle import load_bundle_case
        return load_bundle_case(spec)
    return load_local_case(spec)


def scalar_image(path):
    image = read_image(path)
    if image.GetDimension() != 3 or image.GetNumberOfComponentsPerPixel() != 1:
        raise ValueError(f"Expected a 3D scalar image: {path.name}")
    if not np.isfinite(sitk.GetArrayViewFromImage(image)).all():
        raise ValueError(f"Non-finite voxel in {path.name}")
    return image


def label_image(path, reference):
    image = scalar_image(path)
    if not same_grid(image, reference):
        raise ValueError(f"{path.name} does not match the corresponding volume geometry")
    if not np.isin(sitk.GetArrayViewFromImage(image), [0, *map(int, CLASS_MAP)]).all():
        raise ValueError(f"Only integer IDs 0 through 14 are supported: {path.name}")
    return sitk.Cast(image, sitk.sitkUInt8)


def load_local_case(spec):
    """Read the source in its own grid. Never treat aligned CT labels as reviewed."""
    from landmark_workbench.globe_registration import read_registration_affine

    directory = spec.mri_path.parent
    native = sitk.Cast(scalar_image(spec.mri_path), sitk.sitkFloat32)
    direct = spec.source_record
    files = [spec.mri_path]
    labels = sitk.Image(native.GetSize(), sitk.sitkUInt8)
    labels.CopyInformation(native)
    valid = labels + 1
    source = "empty"
    if direct.is_file() and spec.transform.is_file():
        raise ValueError("Supply a native draft or a CT transfer transform, not both.")
    if direct.is_file():
        labels = label_image(direct, native)
        files.append(direct)
        source = "MRI-grid draft"
    elif spec.transform.is_file():
        ct_path = directory / "ct.nii.gz"
        ct = scalar_image(ct_path)
        ct_mask = label_image(spec.native_masks, ct)
        transform = read_registration_affine(spec.transform)
        if transform.GetDimension() != 3 or transform.GetName() != "AffineTransform":
            raise ValueError("Expected DejaView's MRI-to-CT affine.")
        transform.GetInverse()
        # The output is the MRI grid. ITK requires output-to-input coordinates.
        def transfer(image):
            return sitk.Resample(image, native, transform, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)

        valid = transfer(ct_mask * 0 + 1)
        if not sitk.GetArrayViewFromImage(valid).any():
            raise ValueError("No CT coverage on MRI. Check the transform direction.")
        labels = transfer(ct_mask)
        files.extend([ct_path, spec.native_masks, spec.transform])
        source = "CT transfer"

    working = sitk.DICOMOrient(native, "LPS")
    original = sitk.GetArrayFromImage(sitk.DICOMOrient(labels, "LPS"))
    coverage = sitk.GetArrayFromImage(sitk.DICOMOrient(valid, "LPS")) > 0
    hashes = {path.name: sha256(path) for path in files}
    fingerprint = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    provenance = {"source": source, "native_geometry": geometry(native),
                  "display_geometry": geometry(working), "source_sha256": hashes,
                  "nerve_note": "Part of the initial draft, if provided", "nerve_source": source}
    return CaseData(spec, native, working, original, coverage, np.isin(original, (13, 14)),
                    provenance, fingerprint, 0)
