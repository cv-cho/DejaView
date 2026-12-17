# From globe landmarks to MRI contours

[Overview](../README.md) · [User guide](guide.md)

## Why the eyes are useful anchors

The center of a globe is not a visible point. Instead, an operator marks its surface across slices. The [sphere fitter](../landmark_workbench/globe.py) estimates the center and radius by least squares, once for each eye in each scan. Four points on a single plane do not determine a 3D sphere. The solver rejects rank-deficient fits.

A small radial residual in millimeters tells you that the marked points fit a sphere. It does **not** measure registration error at the optic nerve or the muscles.

## From a click to a physical coordinate

A view may be zoomed, flipped or reformatted. The [geometry layer](../landmark_workbench/geometry.py) maps the selected location back to the source volume. NumPy addresses voxels as `[z, y, x]`, while SimpleITK uses continuous indices `(x, y, z)`. For index `i`:

```text
physical point = origin + direction @ (spacing * i)
```

Distances and rotations use physical LPS coordinates in millimeters: left, posterior, superior. A slice number alone cannot establish correspondence between scans.

## What two centers determine

CT stays fixed. The [globe transform](../landmark_workbench/globe_registration.py) aligns the MRI interocular midpoint and the right-to-left axis with those in CT. The ratio of the two interocular distances sets an initial uniform scale. Two centers still leave one rotational degree of freedom: the MRI can turn around the line through the eyes.

```text
MRI point on CT = CT midpoint
                + pitch rotation @ axis scales @ initial rotation
                @ (distance ratio * (MRI point - MRI midpoint))
```

Pitch turns around the CT interocular axis. Per-axis scaling acts in physical coordinates about the CT midpoint and can move the fitted centers. This is an affine adjustment, not a rigid transform. Inspect both globes again after changing scale. The camera rotation in the 3D view never enters the saved transform.

### Why the file names point in opposite directions

To resample an image, SimpleITK visits each **output** point and looks up the corresponding **input** point. In contrast, moving a landmark means directly mapping its coordinate.

| Task | Mapping to apply | Interpolation |
| --- | --- | --- |
| Display MRI on the CT grid | CT → MRI | Linear |
| Move an MRI landmark into CT space | MRI → CT | None |
| Sample a CT label map on the MRI grid | MRI → CT | Nearest neighbor |

Use `T_ct_fixed_to_mri_moving_for_resample.tfm` for the first row and `T_mri_moving_to_ct_fixed_for_overlay.tfm` for the last two. Nearest-neighbor sampling avoids blending distinct integer classes. It does not correct an anatomical mismatch.

## How sparse edits become a volume

1. **Select a label.** The [loader](../eom_workbench/data.py) accepts a blank volume, an MRI-grid draft or a transformed CT mask. The draft remains distinct from authored edits.
2. **Constrain the shape.** On at least two slices, mark contours for the same structure. The [propagation solver](../eom_workbench/propagation.py) interpolates their centers and signed distance fields to define a local search region in physical space.
3. **Use the image.** A spacing-aware Random Walker uses local MRI intensity differences and seeded regions to place boundaries. The solver protects anchor contours, other labels and marked erasures. Large gaps or a result touching the search limit warrant inspection.
4. **Review and save.** A 3D replacement can clear untouched draft voxels for this label outside the selected interval. Inspect both ends in a second plane. The [revision store](../eom_workbench/store.py) records masks and edit maps separately from the input.

Alignment is global. Gaze changes are local. For that reason, the transferred contour is a prompt for review, not a substitute for checking the MRI.
