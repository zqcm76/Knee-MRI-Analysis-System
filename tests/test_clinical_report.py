import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from unittest.mock import patch

from clinical_report import (
    COMPARTMENTS,
    COMPARTMENT_ZH_NAMES,
    REPORT_TEMPLATE_VERSION,
    ROIS,
    ROI_ZH_NAMES,
    _load_vtp_assessed_surface,
    compartment_zh,
    compute_morphometry_summary,
    generate_clinical_report,
    roi_zh,
)


class ClinicalReportTests(unittest.TestCase):
    def test_chinese_roi_and_compartment_mappings(self):
        self.assertEqual(set(ROI_ZH_NAMES.keys()), set(ROIS))
        for code in ROIS:
            zh = roi_zh(code)
            self.assertTrue(any("\u4e00" <= ch <= "\u9fff" for ch in zh))
            self.assertFalse(any(ch.isascii() and ch.isalpha() for ch in zh), f"English leaked in {code}: {zh}")
        for code in ("MFC", "LFC", "MTC", "LTC") + tuple(COMPARTMENTS):
            self.assertIn(code, COMPARTMENT_ZH_NAMES)
            self.assertTrue(any("\u4e00" <= ch <= "\u9fff" for ch in compartment_zh(code)))

    def test_vtp_parser_synthetic(self):
        vtp = (
            '<?xml version="1.0"?>'
            '<VTKFile type="PolyData" version="0.1" byte_order="LittleEndian">'
            '<PolyData><Piece NumberOfPoints="4" NumberOfPolys="2" NumberOfVerts="0" NumberOfLines="0" NumberOfStrips="0">'
            '<PointData/>'
            '<CellData>'
            '<DataArray type="UInt8" Name="coverage_class" NumberOfComponents="1" format="ascii">1 2</DataArray>'
            '<DataArray type="Float64" Name="thickness_mm" NumberOfComponents="1" format="ascii">2.5 0</DataArray>'
            '</CellData>'
            '<Points><DataArray type="Float64" Name="Points" NumberOfComponents="3" format="ascii">'
            '0 0 0 1 0 0 0 1 0 1 1 0'
            '</DataArray></Points>'
            '<Polys>'
            '<DataArray type="Int64" Name="connectivity" NumberOfComponents="1" format="ascii">0 1 2 1 3 2</DataArray>'
            '<DataArray type="Int64" Name="offsets" NumberOfComponents="1" format="ascii">3 6</DataArray>'
            '</Polys>'
            '</Piece></PolyData></VTKFile>'
        )
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "tiny.vtp"
            p.write_text(vtp, encoding="utf-8")
            pts, faces, th, cov = _load_vtp_assessed_surface(p)
            self.assertEqual(pts.shape, (4, 3))
            self.assertEqual(faces.shape, (2, 3))
            np.testing.assert_allclose(th, [2.5, 0.0])
            np.testing.assert_array_equal(cov, [True, False])

    def test_summary_on_real_oaizib_005(self):
        rdir = ROOT / "registrations" / "oaizib_005"
        if not (rdir / "MorphQuant.csv").is_file():
            self.skipTest("Local oaizib_005 registration artifacts not present")
        summary = compute_morphometry_summary(
            rdir / "MorphQuant.csv",
            compartments_csv=rdir / "MorphQuant_Compartments.csv",
            areas_csv=rdir / "FCL_Areas.csv",
            qc_json=rdir / "registration_qc.json",
        )
        # Strict JSON serializability (no NaN/Inf)
        encoded = json.dumps(summary, allow_nan=False)
        self.assertTrue(len(encoded) > 100)
        self.assertEqual(len(summary["regions"]), 20)
        for r in ROIS:
            self.assertIn(r, summary["regions"])
        for c in COMPARTMENTS:
            self.assertIn(c, summary["compartments"])
        self.assertEqual(len(summary["areas"]), 20)

        reg = summary["regions"]
        bm = summary["spatial_biomarkers"]
        peri_mtc = np.mean([reg[r]["Mean Thickness"] for r in ("aMTC", "eMTC", "pMTC", "iMTC")])
        peri_mfc = np.mean([reg[r]["Mean Thickness"] for r in ("aMFC", "ecMFC", "icMFC", "pMFC")])
        fc_vals = [reg[r]["Mean Thickness"] for r in ROIS[:10]]
        self.assertAlmostEqual(bm["grad_cMTC_vs_periMTC"], reg["cMTC"]["Mean Thickness"] - peri_mtc, places=9)
        self.assertAlmostEqual(bm["grad_ccMFC_vs_periMFC"], reg["ccMFC"]["Mean Thickness"] - peri_mfc, places=9)
        self.assertAlmostEqual(bm["rel_aLFC_Th"], reg["aLFC"]["Mean Thickness"] / np.mean(fc_vals), places=9)
        self.assertAlmostEqual(bm["rel_ccMFC_Th"], reg["ccMFC"]["Mean Thickness"] / np.mean(fc_vals), places=9)
        self.assertAlmostEqual(bm["thick_cv_FC"], np.std(fc_vals, ddof=1) / np.mean(fc_vals), places=9)
        self.assertIn(summary["risk"]["level"], ("low", "moderate", "high"))

    def test_generate_report_real_case_with_vtp(self):
        img = Path(r"E:\OAIZIB-CM\nnUNet_raw\Dataset001_KneeSeg\imagesTr\oaizib_005_0000.nii.gz")
        seg = Path(r"E:\OAIZIB-CM\nnUNet_raw\Dataset001_KneeSeg\labelsTr\oaizib_005.nii.gz")
        rdir = ROOT / "registrations" / "oaizib_005"
        smoke_dir = Path(r"C:\Users\len\.gemini\antigravity\brain\59d43399-02b6-4f22-b00c-a8894d7662c7\scratch\smoke_m1")
        if not (img.is_file() and seg.is_file() and (rdir / "MorphQuant.csv").is_file()):
            self.skipTest("Local oaizib_005 files not present")
        femur_vtp = smoke_dir / "femur_thickness.vtp" if (smoke_dir / "femur_thickness.vtp").is_file() else None
        tibia_vtp = smoke_dir / "tibia_thickness.vtp" if (smoke_dir / "tibia_thickness.vtp").is_file() else None
        with tempfile.TemporaryDirectory() as d:
            out_pdf = Path(d) / "report.pdf"
            out_png = Path(d) / "report.png"
            generate_clinical_report(
                image_path=img,
                seg_path=seg,
                warped_seg_path=rdir / "warped_template_seg.nii.gz",
                morph_csv=rdir / "MorphQuant.csv",
                out_pdf=out_pdf,
                out_png=out_png,
                compartments_csv=rdir / "MorphQuant_Compartments.csv",
                areas_csv=rdir / "FCL_Areas.csv",
                qc_json=rdir / "registration_qc.json",
                femur_vtp=femur_vtp,
                tibia_vtp=tibia_vtp,
                case_id="oaizib_005",
                knee_side="right",
                seg_mode="ensemble",
            )
            self.assertTrue(out_pdf.read_bytes().startswith(b"%PDF-"))
            self.assertTrue(out_png.read_bytes().startswith(b"\x89PNG"))

    def test_ensure_clinical_report_invalidates_stale_cache(self):
        from app.server import analysis_service

        with tempfile.TemporaryDirectory() as d:
            case_dir = Path(d)
            out = case_dir / "morphometry"
            out.mkdir(parents=True)
            (case_dir / "case.json").write_text(
                json.dumps({"filename": "demo.nii.gz", "knee_side": "right", "seg_mode": "ensemble"}),
                encoding="utf-8",
            )
            pdf_path = out / "clinical_report.pdf"
            png_path = out / "clinical_report.png"
            # Seed stale pre-version cache files
            pdf_path.write_bytes(b"%PDF-stale")
            png_path.write_bytes(b"\x89PNGstale")

            calls = []

            def fake_generate(**kwargs):
                calls.append(kwargs)
                Path(kwargs["out_pdf"]).write_bytes(b"%PDF-new")
                Path(kwargs["out_png"]).write_bytes(b"\x89PNGnew")

            with patch("clinical_report.generate_clinical_report", side_effect=fake_generate):
                analysis_service.ensure_clinical_report(case_dir)
                self.assertEqual(len(calls), 1)
                self.assertEqual(pdf_path.read_bytes(), b"%PDF-new")
                self.assertEqual(
                    (out / "clinical_report.version").read_text(encoding="utf-8").strip(),
                    REPORT_TEMPLATE_VERSION,
                )
                # Second call with fresh matching version uses cache
                analysis_service.ensure_clinical_report(case_dir)
                self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
