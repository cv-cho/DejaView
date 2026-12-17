<div align="center">
  <img src="landmark_workbench/DejaView-logo.png" alt="DejaView" width="310">
  <h1>DejaView · Orbital CT–MRI Workbenches</h1>
  <p><strong>Align the eyes in 3D. Trace the structures that still move.</strong></p>
  <p>
    <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
    <a href="docs/guide.md">User guide</a> &nbsp;·&nbsp;
    <a href="docs/geometry.md">Geometry &amp; algorithms</a> &nbsp;·&nbsp;
    <a href="tests/test_workbenches.py">Tests</a>
  </p>
</div>

DejaView is a pair of Python desktop tools built for orbital CT–MRI research in thyroid eye disease. A head can be aligned while the eyes look in different directions. In that case, a CT contour projected onto MRI can miss the muscle it was meant to outline.

The two workbenches separate those tasks: **registration** puts the scans in a shared physical frame; **segmentation** lets an annotator correct individual structures on the MRI itself.

## 01 &nbsp; Globe-based registration

![DejaView registration window with fixed CT, moving MRI, fitted globe centers, a 3D point cloud and cursor magnifier](docs/images/registration.png)

Mark the surface of each globe on several slices. DejaView fits four spheres in physical space and aligns the line between the two centers. Rotate around that line to refine pitch, then inspect the result in independent axial, coronal and sagittal views.

- Compare CT and MRI side by side, or inspect the MRI resampled onto CT.
- Rotate the 3D view without changing the alignment. Adjust pitch and scale separately.
- Save landmark coordinates, forward and inverse transforms, and a resampled MRI volume.

## 02 &nbsp; MRI segmentation

![DejaView coronal T2 annotation window with bilateral muscle and optic nerve labels, anchor slices and a magnified nerve](docs/images/segmentation.png)

Start with a blank MRI or a draft mask. Mark a few slices, propagate between them with a bounded 3D Random Walker, and inspect the result before marking a structure as reviewed.

- Edit **14 bilateral labels** across seven structures with click-and-drag selection, polygons, brushes and a 3D move tool.
- Keep T1 and T2 annotations independent. Switch T2 Dixon contrasts without moving the mask.
- Recover prior edits from versioned masks and SQLite. An autosaved contour is not automatically a reviewed label.

*The images above are demonstration screenshots of the research interface with case identifiers hidden. Solid MRI edits and dashed CT drafts are distinguished in the segmentation screenshot. The interactive demos below use generated shapes, not these scans.*

## Quick start

**Python 3.12 · PyQt6 · SimpleITK · NumPy · SciPy · scikit-image**

Tested on Windows with a clean Python 3.12 environment. A graphical desktop is required. No CUDA, model weights or dataset download is needed.

```bash
git clone https://github.com/cv-cho/DejaView.git
cd DejaView
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in a POSIX shell. Then run:

```bash
python -m pip install -r requirements.txt
python dejaview.py register --demo
python dejaview.py segment --demo
```

Each command opens one application. Close the first window to start the second. Demo sessions use temporary, procedurally generated volumes. Closing the application discards demo edits.

| Try this | What to look for |
| --- | --- |
| Registration: press **Shift**, then **T** and scroll over the 3D view. | The MRI rotates around the globe axis while the CT stays fixed. Press **V** to move the camera instead. |
| Segmentation: press **7**, then **L**. Move between slices with **A / S**. | Follow the left optic nerve in coronal T2. Use **G** to draw a polygon, **Enter** to close it and **Ctrl+Z** to undo. |

For persistent work, see the [NIfTI folder layout, label IDs and keyboard guide](docs/guide.md). The [technical notes](docs/geometry.md) explain why the two resampling directions differ.

## Engineering notes

| Component | Implementation |
| --- | --- |
| Registration | [Sphere fitting](landmark_workbench/globe.py) · [physical transforms](landmark_workbench/globe_registration.py) · [3D visualization](landmark_workbench/three_d_view.py) |
| Annotation | [2D selection](eom_workbench/assisted.py) · [3D propagation](eom_workbench/propagation.py) · [edit history](eom_workbench/editing.py) |
| Persistence | [Landmark store](landmark_workbench/store.py) · [revision store](eom_workbench/store.py) · [ZIP export](eom_workbench/result_archive.py) |
| Verification | [Synthetic phantom](phantom.py) · [geometry, integrity and propagation tests](tests/test_workbenches.py) |

```bash
python -m unittest discover -s tests -v
```

## Scope and privacy

Research software, not a diagnostic device. DejaView assists with registration and annotation; it does not predict disease, synthesize scans or certify anatomical correspondence. Clinical source volumes, patient lists, editable masks, annotation databases and model weights are not distributed. Keep all private data and exports outside the checkout. Do not attach clinical data to public issues or pull requests.
