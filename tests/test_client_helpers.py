import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.client.case_loader import (
    CLINICAL_SHORTCUTS,
    compute_window_level,
    coverage_palette,
    discover_local_case_bundle,
    fcl_severity_rgb,
    format_cursor_readout,
    format_pick_readout,
    reslice_plane_to_voxel,
    roi20_palette,
    step_voxel_in_view,
    thickness_palette_rgb,
    voxel_to_reslice_plane,
    voxel_to_world_ras,
    world_ras_to_voxel,
)


def _write_dummy_morph(path: Path) -> None:
    path.write_text(
        "Row,aMFC,ecMFC,ccMFC,icMFC,pMFC,aLFC,ecLFC,ccLFC,icLFC,pLFC,"
        "aMTC,eMTC,pMTC,iMTC,cMTC,aLTC,eLTC,pLTC,iLTC,cLTC\n"
        + "FCL," + ",".join(["1.0"] * 20) + "\n"
        + "Mean Thickness," + ",".join(["2.5"] * 20) + "\n"
        + "Surface Area," + ",".join(["200.0"] * 20) + "\n"
        + "Volume," + ",".join(["500.0"] * 20) + "\n",
        encoding="utf-8",
    )


class ClientHelperTests(unittest.TestCase):
    def test_coverage_palette(self):
        palette = coverage_palette()
        np.testing.assert_array_equal(palette[0], [180, 180, 180])
        np.testing.assert_array_equal(palette[2], palette[0])
        np.testing.assert_array_equal(palette[1], [45, 190, 80])

    def test_format_pick_readout(self):
        arrays = {
            "coverage_class": np.array([0, 1, 2, 1], dtype=np.uint8),
            "thickness_mm": np.array([-1.0, 2.84, 0.0, -1.0], dtype=np.float64),
            "thickness_valid": np.array([0, 1, 1, 0], dtype=np.uint8),
            "roi_id": np.array([0, 3, 15, 3], dtype=np.int32),
            "fcl_percent": np.array([-1.0, 3.2, 24.5, 3.2], dtype=np.float64),
            "fcl_valid": np.array([0, 1, 1, 1], dtype=np.uint8),
        }
        rfcl = {
            "3": {"name": "ccMFC", "fcl_percent": 3.2},
            "15": {"name": "cMTC", "fcl_percent": 24.5},
        }
        self.assertIn("悬停或点击", format_pick_readout(-1, arrays, rfcl))
        self.assertIn("未评估骨面", format_pick_readout(0, arrays, rfcl))
        r_cov = format_pick_readout(1, arrays, rfcl)
        self.assertIn("内侧股骨中央核心区", r_cov)
        self.assertIn("2.84 mm", r_cov)
        self.assertIn("3.2%", r_cov)
        r_def = format_pick_readout(2, arrays, rfcl)
        self.assertIn("内侧胫骨中央区", r_def)
        self.assertIn("dAB", r_def)
        self.assertIn("0.00 mm", r_def)
        self.assertIn("24.5%", r_def)
        self.assertIn("无效", format_pick_readout(3, arrays, rfcl))

    def test_non_red_palettes_and_fcl_severity(self):
        roi_pal = roi20_palette()
        self.assertEqual(roi_pal.shape, (21, 3))
        unique_rois = {tuple(row) for row in roi_pal[1:].tolist()}
        self.assertEqual(len(unique_rois), 20)
        for r, g, b in roi_pal[1:].tolist():
            self.assertFalse(r > 210 and g < 100, f"Unexpected red ROI color: {(r, g, b)}")

        xs = np.linspace(0.0, 1.0, 50)
        th_cols = thickness_palette_rgb(xs)
        self.assertEqual(th_cols.shape, (50, 3))
        for r, g, b in th_cols.tolist():
            self.assertFalse(r > 210 and g < 100, f"Unexpected red thickness color: {(r, g, b)}")

        fcl0 = fcl_severity_rgb(0.0)
        fcl1 = fcl_severity_rgb(1.0)
        self.assertGreater(int(fcl0[1]), int(fcl0[0]))  # green at 0%
        self.assertGreater(int(fcl1[0]), int(fcl1[1]))  # red at 100%

    def test_step_voxel_in_view(self):
        shape = (10, 20, 30)
        cur = (5, 10, 15)
        # Sagittal (x): u=y, v=z, normal=x
        self.assertEqual(step_voxel_in_view("x", "right", cur, shape, 1), (5, 11, 15))
        self.assertEqual(step_voxel_in_view("x", "left", cur, shape, 5), (5, 5, 15))
        self.assertEqual(step_voxel_in_view("x", "up", cur, shape, 1), (5, 10, 16))
        self.assertEqual(step_voxel_in_view("x", "down", cur, shape, 1), (5, 10, 14))
        self.assertEqual(step_voxel_in_view("x", "next", cur, shape, 2), (7, 10, 15))
        self.assertEqual(step_voxel_in_view("x", "first", cur, shape), (0, 10, 15))
        self.assertEqual(step_voxel_in_view("x", "last", cur, shape), (9, 10, 15))
        # Coronal (y): u=x, v=z, normal=y
        self.assertEqual(step_voxel_in_view("y", "right", cur, shape, 1), (6, 10, 15))
        self.assertEqual(step_voxel_in_view("y", "next", cur, shape, 1), (5, 11, 15))
        self.assertEqual(step_voxel_in_view("y", "last", cur, shape), (5, 19, 15))
        # Axial (z): u=x, v=y, normal=z
        self.assertEqual(step_voxel_in_view("z", "up", cur, shape, 1), (5, 11, 15))
        self.assertEqual(step_voxel_in_view("z", "prev", cur, shape, 5), (5, 10, 10))
        # Clamping
        self.assertEqual(step_voxel_in_view("z", "next", (5, 10, 29), shape, 5), (5, 10, 29))
        self.assertEqual(step_voxel_in_view("z", "prev", (5, 10, 0), shape, 5), (5, 10, 0))

    def test_compute_window_level(self):
        w, l = compute_window_level(1000.0, 500.0, 50.0, 0.0, 1000.0)
        self.assertAlmostEqual(w, 1000.0)
        self.assertLess(l, 500.0)  # drag right -> lower level -> brighter
        w_up, _ = compute_window_level(1000.0, 500.0, 0.0, -40.0, 1000.0)
        self.assertLess(w_up, 1000.0)  # drag up -> narrower window -> higher contrast
        w_lo, _ = compute_window_level(10.0, 500.0, 0.0, -5000.0, 1000.0)
        self.assertGreater(w_lo, 0.0)  # clamped above zero

    def test_clinical_shortcuts_catalog(self):
        self.assertTrue(len(CLINICAL_SHORTCUTS) >= 15)
        joined = " | ".join(k for _, k, _ in CLINICAL_SHORTCUTS)
        for expected in ("Space", "S", "W", "A / D", "Q / E", "Ctrl+F"):
            self.assertIn(expected, joined)

    def test_discover_local_case_bundle_server_layout(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            for sub in ("input", "segmentation", "registration", "morphometry"):
                (base / sub).mkdir()
            (base / "case.json").write_text(
                json.dumps({"case_id": "abc-123", "knee_side": "right", "filename": "demo.nii.gz"}),
                encoding="utf-8",
            )
            (base / "input" / "image_0000.nii.gz").write_bytes(b"mri")
            (base / "segmentation" / "image.nii.gz").write_bytes(b"seg")
            (base / "registration" / "warped_template_seg.nii.gz").write_bytes(b"reg")
            (base / "registration" / "registration_qc.json").write_text(
                json.dumps({"femur_dice": 0.98, "operational_qc_pass": True}),
                encoding="utf-8",
            )
            _write_dummy_morph(base / "morphometry" / "MorphQuant.csv")
            (base / "morphometry" / "bone_coverage.vtp").write_text("<VTKFile/>", encoding="utf-8")
            (base / "morphometry" / "coverage_manifest.json").write_text("{}", encoding="utf-8")
            (base / "morphometry" / "femur_thickness.vtp").write_text("<VTKFile/>", encoding="utf-8")
            (base / "morphometry" / "tibia_thickness.vtp").write_text("<VTKFile/>", encoding="utf-8")
            (base / "morphometry" / "thickness_manifest.json").write_text("{}", encoding="utf-8")

            b = discover_local_case_bundle(base)
            self.assertEqual(b["case_id"], "abc-123")
            self.assertEqual(b["filename"], "demo.nii.gz")
            self.assertTrue(b["mri_path"].endswith("image_0000.nii.gz"))
            self.assertTrue(b["has_coverage"])
            self.assertTrue(b["has_thickness"])
            self.assertTrue(b["qc"]["operational_qc_pass"])
            self.assertEqual(len(b["metrics"]["regions"]), 20)
            self.assertIn("spatial_biomarkers", b["summary"])

    def test_discover_local_case_bundle_cache_layout(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            (base / "segmentation.nii.gz").write_bytes(b"seg")
            (base / "warped_template_seg.nii.gz").write_bytes(b"reg")
            (base / "registration_qc.json").write_text(json.dumps({"femur_dice": 0.97}), encoding="utf-8")
            _write_dummy_morph(base / "MorphQuant.csv")
            b = discover_local_case_bundle(base)
            self.assertIsNone(b["mri_path"])
            self.assertIn("segmentation", b["files"])
            self.assertIn("registration", b["files"])
            self.assertFalse(b["has_coverage"])
            self.assertEqual(len(b["metrics"]["regions"]), 20)

    def test_discover_local_case_bundle_real_oaizib_005(self):
        rdir = ROOT / "registrations" / "oaizib_005"
        if not (rdir / "MorphQuant.csv").is_file():
            self.skipTest("Local oaizib_005 registration artifacts not present")
        b = discover_local_case_bundle(rdir)
        self.assertIn("qc", b)
        self.assertIn("spatial_biomarkers", b["summary"])
        self.assertEqual(len(b["summary"]["regions"]), 20)

    def test_mpr_reslice_plane_round_trip_and_bounds(self):
        shape = (160, 384, 384)
        spacing = (0.7, 0.364583, 0.364583)
        target = (42, 137, 251)
        for axis in ("x", "y", "z"):
            u, v = voxel_to_reslice_plane(axis, target, shape, spacing)
            recovered = reslice_plane_to_voxel(axis, u, v, target, shape, spacing)
            self.assertEqual(recovered, target)
        # Clicking far outside volume returns None
        self.assertIsNone(reslice_plane_to_voxel("z", 9999.0, 0.0, target, shape, spacing))
        self.assertIsNone(reslice_plane_to_voxel("x", 0.0, -9999.0, target, shape, spacing))

    def test_world_ras_oblique_round_trip_and_readout(self):
        # Simple oblique affine (rotation + anisotropic spacing + translation)
        theta = np.deg2rad(15.0)
        rot = np.array([
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ])
        affine = np.eye(4)
        affine[:3, :3] = rot @ np.diag([0.7, 0.4, 0.4])
        affine[:3, 3] = [-35.2, -70.5, -52.1]
        shape = (160, 384, 384)
        vox = (55, 200, 180)
        ras = voxel_to_world_ras(vox, affine)
        self.assertEqual(world_ras_to_voxel(ras, affine, shape), vox)
        self.assertIsNone(world_ras_to_voxel((5000.0, 0.0, 0.0), affine, shape))

        txt = format_cursor_readout(vox, ras, intensity=123.4, seg_label=2)
        self.assertIn("体素 (56, 201, 181)", txt)
        self.assertIn("MRI 灰度 123.4", txt)
        self.assertIn("股骨软骨 (FC)", txt)


if __name__ == "__main__":
    unittest.main()
