"""Start a DejaView desktop workbench with an explicit, local workspace."""
import argparse
import csv
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

from eom_workbench.data import CaseSpec, sha256

os.environ["QT_API"] = "pyqt6"


def discover(root, registration):
    queue = {}
    for folder in sorted(root.iterdir(), key=lambda p: (len(p.name), p.name)):
        if not folder.is_dir() or not re.fullmatch(r"[0-9]{1,12}", folder.name):
            continue
        if registration and not (folder / "ct.nii.gz").is_file():
            continue
        for sequence in ("T1", "T2"):
            stem = sequence.lower()
            path = folder / f"{stem}.nii.gz"
            if not path.is_file():
                continue
            spec = CaseSpec(folder.name, sequence, {"mri_series_uid": f"{folder.name}-{sequence}"},
                            path, folder / "ct_labels.nii.gz", folder / f"{stem}_labels.nii.gz",
                            folder / f"{stem}_to_ct.tfm", path)
            queue.setdefault(folder.name, {})[sequence] = spec
    if not queue:
        raise ValueError("No eligible cases. Check the directory layout in docs/guide.md.")
    return queue


def registration_inputs(queue, output):
    """Create private, content-bound worklists. Do not reuse points on changed input."""
    manifest = output / "series.csv"
    worklist = output / "queue.csv"
    rows = []
    for key, cases in queue.items():
        ct = next(iter(cases.values())).mri_path.with_name("ct.nii.gz")
        volumes = {"CT": ct, **{mode: spec.mri_path for mode, spec in cases.items()}}
        for mode, path in volumes.items():
            rows.append(dict(patient_id=key, modality="CT" if mode == "CT" else "MR",
                             series_description="AX" if mode == "CT" else mode,
                             series_uid=f"{key}-{mode}-{sha256(path)}",
                             volume_path=str(path), study_path=str(path.parent)))
    if manifest.is_file():
        with manifest.open(encoding="utf-8", newline="") as f:
            prev = {row["series_uid"] for row in csv.DictReader(f)}
        if not prev.issubset({row["series_uid"] for row in rows}):
            raise ValueError("Volumes were changed or removed. Choose a new --output directory.")
    for path, records in [(manifest, rows), (worklist, [dict(patient_id=k) for k in queue])]:
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    return manifest, worklist, rows


def launch(tool, root, output, case, sequence, demo=False):
    from PyQt6.QtWidgets import QApplication
    from PyQt6.QtCore import QTimer

    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName("DejaView")
    queue = discover(root, tool == "register")
    output.mkdir(parents=True, exist_ok=True)
    if case and case not in queue:
        raise ValueError("Requested case is not available.")
    if sequence:
        case = case or next((key for key in queue if sequence in queue[key]), None)
        if not case or sequence not in queue[case]:
            raise ValueError(f"No eligible {sequence} volume.")
    if tool == "register":
        from landmark_workbench.dual_view_app import DualViewWorkbench

        case = case or next(iter(queue))
        sequence = sequence or next(iter(queue[case]))
        manifest, worklist, rows = registration_inputs(queue, output)
        viewer = DualViewWorkbench(manifest, case, output / "annotations.sqlite",
                                   mri_series_description=sequence, work_queue_csv=worklist)
        try:
            if demo:
                from phantom import seed_points
                seed_points(viewer.store, rows)
                def center_demo():
                    for panel, mode in ((viewer.left_panel, "CT"), (viewer.right_panel, "MRI")):
                        center = viewer.current_globe_sphere_fits()[mode, "L"].center_lps
                        xyz = viewer.image_for_panel(panel).TransformPhysicalPointToIndex(center)
                        panel.slider.setValue(xyz[::-1][viewer.slice_axis(panel.view())])
                    viewer.update_globe_registration_preview(
                        write_outputs=False, switch_to_preview=False, echo=False)

                QTimer.singleShot(0, center_demo)
            viewer.launch()
        finally:
            viewer.store.close()
    else:
        from eom_workbench.qt_app import EOMWindow

        win = EOMWindow(root, queue, output, case, interactive=False)
        if sequence or demo:
            win.preferred_modality = sequence or "T2"
        if not win.open_patient(case or win.start_patient):
            raise ValueError("; ".join(map(str, win.errors)))
        win.interactive = True
        win.showMaximized()
        app.exec()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool", choices=("register", "segment"))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", type=Path, help="Local parent directory of numeric case folders")
    source.add_argument("--demo", action="store_true", help="Temporary geometric phantom, no patient files")
    parser.add_argument("--output", type=Path, help="Separate persistent work directory for --data")
    parser.add_argument("--case", help="Local pseudonymous case key")
    parser.add_argument("--sequence", choices=("T1", "T2"))
    args = parser.parse_args()
    os.environ.pop("OPTICAL_REGISTRATION_PACKAGE", None)
    try:
        if args.demo:
            if args.output or args.case:
                parser.error("--demo runs in a disposable directory. Omit --output and --case.")
            from phantom import generate
            with TemporaryDirectory(prefix="dejaview-") as tmp:
                root = Path(tmp) / "input"
                generate(root)
                launch(args.tool, root, Path(tmp) / "work", None, args.sequence, demo=True)
        else:
            if not args.data.is_dir() or not args.output:
                parser.error("Use --data INPUT --output WORK with a valid input folder.")
            root, output = args.data.resolve(), args.output.resolve()
            if root.is_relative_to(output) or output.is_relative_to(root):
                parser.error("Input and output must be separate directory trees.")
            repo = Path(__file__).resolve().parent
            if root.is_relative_to(repo) or output.is_relative_to(repo):
                parser.error("Keep private inputs and generated work outside this checkout.")
            launch(args.tool, root, output / args.tool, args.case, args.sequence)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
