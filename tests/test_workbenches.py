"""Offline checks: all inputs are geometric fixtures in temporary directories."""
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import SimpleITK as sitk

from dejaview import discover, registration_inputs
from eom_workbench.data import load_case
from eom_workbench.editing import EditSession, plane
from eom_workbench.propagation import prepare_volume, solve_volume
from eom_workbench.result_archive import export_saved
from eom_workbench.store import CorrectionStore, SaveConflict
from landmark_workbench.globe import fit_sphere_lps
from landmark_workbench.globe_registration import estimate_globe_manual_initializer, rotation_from_vectors
from landmark_workbench.globe_registration import write_registration_image as save
from phantom import SHIFT, generate


class GeometryTest(unittest.TestCase):
    def test_concentric_fit_and_direction(self):
        unit = np.vstack((np.eye(3), -np.eye(3)))
        def eyes(shift):
            return {side: fit_sphere_lps(12 * unit + [x, 0, 0] + shift)
                    for side, x in (("L", 31), ("R", -31))}

        ct, mr = eyes(SHIFT["CT"]), eyes(SHIFT["T2"])
        result = estimate_globe_manual_initializer(ct, mr)
        for side in ("L", "R"):
            fixed, moving = ct[side].center_lps, mr[side].center_lps
            np.testing.assert_allclose(result.transform_fixed_to_moving.TransformPoint(fixed), moving, atol=1e-6)
            np.testing.assert_allclose(result.transform_moving_to_fixed.TransformPoint(moving), fixed, atol=1e-6)

    def test_coplanar_points_rejected(self):
        with self.assertRaises(ValueError):
            fit_sphere_lps([[1, 0, 1], [-1, 0, 1], [0, 1, 1], [0, -1, 1]])

    def test_opposite_vectors(self):
        rot = rotation_from_vectors(np.array([1, 0, 0]), np.array([-1, 0, 0]))
        np.testing.assert_allclose(rot[:, 0], [-1, 0, 0], atol=1e-6)
        self.assertAlmostEqual(np.linalg.det(rot), 1.0)


class LocalFilesTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.input = self.root / "input"
        self.case = self.input / "1"
        self.case.mkdir(parents=True)
        self.raw = sitk.Image([20, 19, 18], sitk.sitkFloat32)
        self.raw.SetSpacing((.5, 1., 2.))
        self.raw.SetOrigin((-10., 3., 5.))
        self.raw.SetDirection((-1., 0., 0., 0., 1., 0., 0., 0., -1.))
        save(self.raw, self.case / "t2.nii.gz")
        self.queue = discover(self.input, False)

    def load(self):
        return load_case(self.input, self.queue["1"]["T2"])

    def test_mask_geometry_rejected(self):
        wrong = sitk.Image(self.raw.GetSize(), sitk.sitkUInt8)
        save(wrong, self.case / "t2_labels.nii.gz")
        with self.assertRaisesRegex(ValueError, "geometry"):
            self.load()

    def test_ct_to_mr_uses_output_to_input_and_nearest_neighbor(self):
        save(self.raw, self.case / "ct.nii.gz")
        label = sitk.Cast(self.raw, sitk.sitkUInt8)
        label[8, 8, 7] = 13
        save(label, self.case / "ct_labels.nii.gz")
        affine = sitk.AffineTransform(3)
        affine.SetTranslation((1., 0., 0.))
        sitk.WriteTransform(affine, str(self.case / "t2_to_ct.tfm"))
        case = self.load()
        self.assertEqual(case.native_image(case.original)[10, 8, 7], 13)
        self.assertEqual(np.count_nonzero(case.original), 1)
        self.assertFalse(case.valid.all())

    def test_edit_restore_and_export(self):
        case = self.load()
        store = CorrectionStore(self.root / "edits")
        def session():
            return EditSession(case.original, case.working_image.GetSpacing())

        edit = session()
        mask = np.zeros((19, 20), bool)
        mask[6:9, 10:14] = True
        edit.replace_selection("Axial", 4, mask, 3, register=True)
        self.assertTrue(edit.undo())
        self.assertFalse(edit.labels.any())
        self.assertTrue(edit.redo())
        self.assertEqual(store.save(case, edit, 0), 1)
        with self.assertRaises(SaveConflict):
            store.save(case, edit, 0)
        restored = session()
        self.assertEqual(store.restore(case, restored), 1)
        np.testing.assert_array_equal(restored.labels, edit.labels)
        bundle, _ = export_saved(self.input, store.root, local_queue=self.queue)
        with ZipFile(bundle) as archive:
            self.assertEqual({Path(p).name for p in archive.namelist()},
                             {"labels.nii.gz", "edited_voxels.nii.gz", "metadata.json", "snapshot_manifest.json"})
        self.assertEqual(len(list(self.case.iterdir())), 1)

    def test_inputs_cannot_silently_change(self):
        save(self.raw, self.case / "ct.nii.gz")
        queue = discover(self.input, True)
        registration_inputs(queue, self.root)
        self.raw[1, 2, 3] = 10
        save(self.raw, self.case / "t2.nii.gz")
        with self.assertRaisesRegex(ValueError, "changed"):
            registration_inputs(queue, self.root)


class PropagationTest(unittest.TestCase):
    def test_anchor_preservation(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp)
            generate(source)
            case = load_case(source, discover(source, False)["1"]["T2"])
            session = EditSession(np.zeros_like(case.original), case.working_image.GetSpacing())
            for index in (25, 27):
                anchor = plane(case.original, "Coronal", index) == 1
                session.replace_selection("Coronal", index, anchor, 1, register=True)
            problem = prepare_volume(sitk.GetArrayFromImage(case.working_image), session, "Coronal", 1, 25, 27)
            result = solve_volume(problem)
            for index in (25, 27):
                np.testing.assert_array_equal(result.plane_mask(session.labels.shape, "Coronal", index),
                                              plane(case.original, "Coronal", index) == 1)
            self.assertTrue(result.plane_mask(session.labels.shape, "Coronal", 26).any())
