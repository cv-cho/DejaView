# DejaView user guide

[Overview](../README.md) · [Geometry and algorithms](geometry.md)

## Start with local volumes

The desktop launcher accepts **3D scalar NIfTI** volumes. Use CT in HU and MRI in its original spatial grid. If starting from DICOM, convert a single, verified series per modality first. Do not feed individual slices, rendered PNGs or 4D time series to the launcher.

Create a dedicated **input directory outside the repository**. Use one numeric pseudonym per case (1–12 digits). Include only cases you are authorized to use. The public tools do not determine study eligibility or perform de-identification.

```text
input/
├── 001/
│   ├── ct.nii.gz
│   ├── t1.nii.gz
│   ├── t2.nii.gz
│   ├── t2_w.nii.gz       optional water-only display reference
│   └── t2_labels.nii.gz  optional draft on the T2 grid
└── 002/
    └── t2.nii.gz         MRI-only annotation
```

Use a separate work directory. In the commands below, `../input` and `../work` sit beside the checkout.

```bash
python dejaview.py register --data ../input --output ../work --case 001 --sequence T1
python dejaview.py segment --data ../input --output ../work --case 001 --sequence T2
```

Both `--case` and `--sequence` are optional. Registration requires CT and at least one MRI. Segmentation requires only an MRI. Input and output must not be nested. Do not reuse one work directory across unrelated datasets.

## Registration

1. **Check orientation.** CT is fixed and MRI moves. Use the corner markers for patient left and right. The same slider index in the two panels does not identify the same location.
2. **Collect points.** In Point mode, click the globe surface in each source volume. Mark both eyes in both modalities. Use at least four non-coplanar points per globe, distributed over multiple slices. Drag a point to refine it; right-click to remove it.
3. **Inspect the fit.** Check the fitted centers, radii and residuals. If a center is missing, add points on another slice. Shift shows the globe-based preview. The CT and MRI point clouds are yellow and cyan respectively.
4. **Refine.** Rotate the camera to inspect the overlap. Adjust pitch around the interocular axis. If needed, adjust scale along the left–right, anterior–posterior or superior–inferior axis. Recheck the globes, orbital walls and adjacent anatomy in more than one plane.
5. **Save.** Click **Save globe transform** to write the affine pair, QC record and resampled MRI. A live preview alone is not an export. Check local muscle and nerve positions separately.

| Control | Action |
| --- | --- |
| Shift | Compute the MRI-on-CT preview |
| V | Rotate the 3D camera by dragging; use the wheel to zoom |
| T | Adjust pitch with the wheel over the 3D pane |
| X / Y / Z | Adjust the selected physical scale with the wheel |
| Q / W | Manual left / right side in sagittal view or as a fallback |
| P / N | Previous / next eligible case for the chosen MRI sequence |
| Ctrl + plus / minus / 0 | Zoom in / out / reset the active image pane |

Axial and coronal clicks use the physical left–right coordinate relative to the volume center. Check laterality especially on off-center or unilateral acquisitions. **Delete current data** removes registration work for the current case across sequences; it is not a single-point undo.

### Transfer a CT draft to MRI

A transferred mask is a starting point, not MRI ground truth. There are three ways to initialize a sequence:

| Mode | Files in the case directory |
| --- | --- |
| Blank | `t2.nii.gz` only |
| Native draft | Add `t2_labels.nii.gz` on the exact same grid |
| CT transfer | Add `ct.nii.gz`, `ct_labels.nii.gz` and `t2_to_ct.tfm` |

For CT transfer, copy **`T_mri_moving_to_ct_fixed_for_overlay.tfm`** from the matching case and sequence under `work/register/001/globe_manual_registration/T2/` and name the copy `t2_to_ct.tfm`. This is the MRI-to-CT mapping, not the inverse used for the MRI-on-CT intensity preview. CT labels must follow the table below and match CT geometry. Verify the patient, sequence and transform identity yourself; matching dimensions alone cannot verify correspondence.

For T1, substitute `t1_labels.nii.gz` or `t1_to_ct.tfm`. Do not supply both a native draft and a transform for the same sequence. Set up drafts **before** starting annotation. Changing the source after editing requires a separate output directory.

## Segmentation

1. Select T1 or T2, a structure and a side. Choose the view with the clearest boundary. Patient left is **L**.
2. Move to the first slice of interest and press **Z**. Move to the last and press **X**. The range belongs to the active structure, modality and plane.
3. Edit at least two nonempty slices within that range. Use **Q** with a left click or drag inside the structure. Right-click to add an exclusion prompt. Use **G** for a polygon when contrast is weak. Check each anchor; add intermediate anchors where shape changes.
4. Press **W**. The solver fills the selected region in 3D. Routine results apply and autosave. If a review is requested, inspect the preview, correct with **B / E**, and press **Enter** to accept or **Esc** to cancel.
5. Inspect slices between anchors and in a second plane. Undo if necessary. Use **More tools and review** to record uncertain or out-of-view structures. Save before leaving the case.

> **Important:** A completed 3D fill can remove untouched initial draft voxels for the selected label even outside the range. Earlier authored MRI corrections are protected. Check both ends. **Reset label on all slices** restores the initial draft of that label, not the whole case.

| Key | Action |
| --- | --- |
| A / S or left / right arrows | Previous / next slice |
| Comma / period | Previous / next structure |
| L / R | Select patient side |
| T | Switch between available T1 and T2 volumes |
| O / Shift+V | T1: lock local contrast / switch axial and coronal around the cursor |
| I | T2: toggle the IN display and optional `t2_w.nii.gz`, falling back to `t2_f.nii.gz` |
| Q / B / E | Assisted selection / brush / erase |
| G | Polygon: click vertices, right-click to undo a vertex, Enter to close |
| V / H | Move a connected 3D label component / pan the view |
| Z / X / W | First slice / last slice / fill in 3D |
| Shift+Q | Explicitly register the current contour as an anchor |
| Ctrl+Z / Ctrl+Y | Undo / redo |
| Ctrl+S | Save now (Cmd+S on macOS) |
| P / N | Previous / next case with the selected modality |

T1 and T2 have independent edits. Switching Dixon contrast changes the display only; selection still uses the base T2. References must have matching size, spacing, origin and direction.

### Label IDs

Use a single integer per voxel, **0 for background**. These are DejaView IDs, not an external segmentation package's native class indices.

| Key | Structure | Left | Right |
| --- | --- | ---: | ---: |
| 1 | Medial rectus | 1 | 2 |
| 2 | Lateral rectus | 3 | 4 |
| 3 | Inferior rectus | 5 | 6 |
| 4 | Superior rectus / levator complex | 7 | 8 |
| 5 | Superior oblique | 9 | 10 |
| 6 | Inferior oblique | 11 | 12 |
| 7 | Optic nerve | 13 | 14 |

The default progress counter tracks 12 labels; the inferior obliques are optional. Green can indicate a saved 3D result, not necessarily a reviewed contour.

## Work products

- **Registration:** `work/register/annotations.sqlite`, private worklists and per-case `globe_manual_registration/<sequence>/` directories. The registered intensity volume is `mri_resampled_to_ct_globe_manual.nii.gz`.
- **Segmentation:** `work/segment/corrections.sqlite` points to versioned `labels.nii.gz`, `edited_voxels.nii.gz` and `metadata.json`. The edit map is not a full reviewed-background mask.
- **Export ZIP** writes the latest edited revisions and a checksum under `work/segment/returns/`. The archive contains masks and metadata. Treat it as sensitive even without the source MRI.

Use the same command and work directory to reopen a case. If a source fingerprint or revision check fails, stop and check the input rather than overwriting existing work.
