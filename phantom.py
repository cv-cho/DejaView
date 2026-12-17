"""A deterministic geometry fixture for testing orientation, alignment and editing.

No patient samples, learned templates or remote resources are used.
"""
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import gaussian_filter

from landmark_workbench.globe_registration import write_registration_image
from landmark_workbench.store import GlobeSurfacePointRecord
from landmark_workbench.volume import read_spatial_image

SHIFT = {"CT": (0, 0, 0), "T1": (3, 5, -2), "T2": (-2, 2, 1)}
RADIUS = 12.0


def volume(mode):
    # x, y, z follow the LPS axes. T2 has coarser sampling along the AP axis.
    spacing = (0.5, 2.0 if mode == "T2" else 0.5, 1.0 if mode == "CT" else 0.5)
    z, y, x = np.ogrid[-32:32:spacing[2], -32:64:spacing[1], -72:72:spacing[0]]
    dx, dy, dz = SHIFT[mode]
    x, y, z = x - dx, y - dy, z - dz
    depth = np.clip(y / 41, 0, 1)
    axis = np.abs(x) - (31 - 12 * depth)
    r = np.hypot(axis, z)
    canal = r < 19 - 10 * depth
    globe = np.sqrt((np.abs(x) - 31)**2 + y*y + z*z)
    skull = (x/68)**2 + ((y-30)/49)**2 + (z/32)**2
    air = ((x / 10)**2 + ((y - 10) / 17)**2 + ((z+4) / 17)**2 < 1)
    tissue = (skull < 1) & ~air
    wall = (tissue & ~canal & ((skull > .84) | (r < 21 - 10 * depth)))
    ct = mode == "CT"
    image = np.full(skull.shape, -1000 if ct else 0, dtype=np.float32)
    image[tissue] = 45 if ct else 75
    image[wall] = 950 if ct else 8
    image[canal & tissue] = -85 if ct else 145
    image[globe <= RADIUS + .8] = 68 if ct else 24
    image[globe <= RADIUS] = 12 if ct else (28 if mode == "T1" else 180)
    labels = np.zeros_like(image, dtype=np.uint8)
    offset = 13 - 8 * depth
    for base, horizontal, vertical, width, height in (
        (1, -offset, 0, 1.9, 3.8), (3, offset, 0, 1.8, 3.5),
        (5, 0, -offset, 3.5, 2), (7, 0, offset, 3.5, 1.8),
        (13, 0, 0, 2.1, 2.1),
    ):
        inside = ((axis-horizontal)/width)**2 + ((z-vertical)/height)**2 < 1
        inside &= (y >= 0) & (y < 40) & (globe > RADIUS)
        labels[inside & (x >= 0)] = base
        labels[inside & (x < 0)] = base + 1
        image[inside] = 58 if ct else (43 if base == 13 else 59)

    noise = np.random.default_rng(7).normal(0, 3.5, size=image.shape).astype(np.float32)
    out = sitk.GetImageFromArray(gaussian_filter(image + noise, .6))
    out.SetOrigin((-72., -32., -32.))
    out.SetSpacing(spacing)
    mask = sitk.GetImageFromArray(labels)
    mask.CopyInformation(out)
    return out, mask


def generate(root: Path):
    folder = root / "1"
    folder.mkdir(parents=True)
    for mode in SHIFT:
        image, mask = volume(mode)
        write_registration_image(image, folder / f"{mode.lower()}.nii.gz")
        if mode != "CT":
            write_registration_image(mask, folder / f"{mode.lower()}_labels.nii.gz")


def seed_points(store, rows):
    for row in rows:
        mode = "CT" if row["modality"] == "CT" else row["series_description"]
        image = read_spatial_image(row["volume_path"])
        for side, x in (("L", 31.), ("R", -31.)):
            center = np.array((x, 0., 0.)) + SHIFT[mode]
            for offset in np.vstack([np.eye(3), -np.eye(3)]):
                point = (center + RADIUS * offset).tolist()
                xyz = list(image.TransformPhysicalPointToContinuousIndex(point))
                store.add_globe_surface_point(GlobeSurfacePointRecord(
                    patient_id=row["patient_id"], study_uid="", series_uid=row["series_uid"],
                    modality="CT" if mode == "CT" else "MRI", side=side,
                    voxel_zyx=xyz[::-1], itk_index_xyz=xyz, physical_lps_mm=point,
                    view_used="Axial", slice_index_used=xyz[2],
                    image_spacing_xyz=list(image.GetSpacing()), image_origin_lps=list(image.GetOrigin()),
                    image_direction_3x3=np.eye(3).tolist(), source="phantom",
                ))
