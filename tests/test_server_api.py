import io
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import nibabel as nib
import numpy as np
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.server import analysis_service, server_app


def _make_nifti_bytes(shape=(4, 4, 4), gz=True, units="mm", finite=True) -> bytes:
    arr = np.ones(shape, dtype=np.float32)
    if not finite:
        arr.flat[0] = np.nan
    affine = np.diag([0.5, 0.5, 0.7, 1.0])
    img = nib.Nifti1Image(arr, affine)
    img.header.set_xyzt_units(xyz=units)
    bio = io.BytesIO()
    if gz:
        import gzip

        file_map = img.make_file_map({"image": bio, "header": bio})
        raw = io.BytesIO()
        img.to_file_map(img.make_file_map({"image": raw, "header": raw}))
        with gzip.GzipFile(fileobj=bio, mode="wb") as gf:
            gf.write(raw.getvalue())
        return bio.getvalue()
    img.to_file_map(img.make_file_map({"image": bio, "header": bio}))
    return bio.getvalue()


class ServerApiTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.data_dir = Path(self._tmp.name)
        self._orig_data = analysis_service.DATA
        analysis_service.DATA = self.data_dir
        server_app.tasks.clear()
        server_app.case_states.clear()

    def tearDown(self):
        analysis_service.DATA = self._orig_data
        server_app.tasks.clear()
        server_app.case_states.clear()
        self._tmp.cleanup()

    def test_health_endpoint(self):
        with TestClient(server_app.app) as client:
            resp = client.get("/health")
            self.assertEqual(resp.status_code, 200)
            body = resp.json()
            self.assertEqual(body["status"], "ok")
            self.assertIn(body["device"], ("cuda", "cpu"))
            self.assertIsInstance(body["available_templates"], list)
            seg = body["segmentation"]
            self.assertIn("available_configs", seg)
            self.assertIn("available_modes", seg)
            self.assertIn("default_mode", seg)
            self.assertIn("registration_ready", body)
            self.assertIsInstance(body["registration_ready"], bool)

    def test_discover_registration_env_override(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            env_dir = Path(tmpdir)
            fake_py = env_dir / ("python.exe" if sys.platform == "win32" else "bin/python")
            fake_cli = env_dir / (
                "Scripts/unigradicon-register.exe"
                if sys.platform == "win32"
                else "bin/unigradicon-register"
            )
            fake_py.parent.mkdir(parents=True, exist_ok=True)
            fake_cli.parent.mkdir(parents=True, exist_ok=True)
            fake_py.write_text("", encoding="utf-8")
            fake_cli.write_text("", encoding="utf-8")
            with patch.dict("os.environ", {"KNEE_REG_PYTHON": str(fake_py)}):
                info = analysis_service.discover_registration_env()
            self.assertTrue(info["ready"])
            self.assertEqual(info["python"], str(fake_py))
            self.assertEqual(info["cli"], str(fake_cli))

    def test_upload_niigz_and_nii(self):
        with TestClient(server_app.app) as client:
            for filename, gz in (("case_a.nii.gz", True), ("case_b.nii", False)):
                payload = _make_nifti_bytes(gz=gz)
                resp = client.post(
                    "/cases",
                    files={"file": (filename, payload, "application/octet-stream")},
                    data={"knee_side": "right"},
                )
                self.assertEqual(resp.status_code, 201, resp.text)
                data = resp.json()
                cid = data["case_id"]
                self.assertEqual(data["filename"], filename)
                # Raw MRI should be downloadable immediately (before any stage completes)
                r_input = client.get(f"/cases/{cid}/files/input")
                self.assertEqual(r_input.status_code, 200, r_input.text)
                self.assertTrue(len(r_input.content) > 0)
                saved = self.data_dir / cid / "input" / "image_0000.nii.gz"
                self.assertTrue(saved.is_file())
                img = nib.load(str(saved))
                self.assertEqual(img.shape, (4, 4, 4))
                self.assertEqual(img.header.get_xyzt_units()[0], "mm")
                np.testing.assert_allclose(img.affine, np.diag([0.5, 0.5, 0.7, 1.0]))

    def test_upload_invalid_rolls_back_dir(self):
        with TestClient(server_app.app) as client:
            # Corrupted bytes
            r1 = client.post(
                "/cases",
                files={"file": ("bad.nii.gz", b"not a nifti", "application/octet-stream")},
                data={"knee_side": "right"},
            )
            self.assertEqual(r1.status_code, 400)
            # 2D image
            r2 = client.post(
                "/cases",
                files={"file": ("two_d.nii", _make_nifti_bytes(shape=(4, 4), gz=False), "application/octet-stream")},
                data={"knee_side": "right"},
            )
            self.assertEqual(r2.status_code, 400)
            # NaN data
            r3 = client.post(
                "/cases",
                files={"file": ("nan.nii", _make_nifti_bytes(gz=False, finite=False), "application/octet-stream")},
                data={"knee_side": "right"},
            )
            self.assertEqual(r3.status_code, 400)
            # Unsupported extension
            r4 = client.post(
                "/cases",
                files={"file": ("notes.txt", b"hello", "text/plain")},
                data={"knee_side": "right"},
            )
            self.assertEqual(r4.status_code, 400)
            self.assertEqual(list(self.data_dir.iterdir()), [])

    def test_task_execution_persistence_and_restart_recovery(self):
        def fake_run_stage(case_dir: Path, stage: str, log_path: Path, seg_mode=None, models=None):
            with log_path.open("a", encoding="utf-8") as log:
                log.write(f"RUNNING {stage} mode={seg_mode}\n")
            if stage == "segmentation":
                p = case_dir / "segmentation" / "image.nii.gz"
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"seg")
            elif stage == "registration":
                r = case_dir / "registration"
                r.mkdir(parents=True, exist_ok=True)
                (r / "warped_template_seg.nii.gz").write_bytes(b"reg")
                (r / "registration_qc.json").write_text(
                    json.dumps({"femur_dice": 0.98}), encoding="utf-8"
                )
            elif stage == "morphometry":
                m = case_dir / "morphometry"
                m.mkdir(parents=True, exist_ok=True)
                (m / "MorphQuant.csv").write_text(
                    "Row,aMFC,ccMFC\n"
                    "FCL,1.0,5.0\n"
                    "Mean Thickness,2.8,2.2\n"
                    "Surface Area,200.0,150.0\n"
                    "Volume,560.0,330.0\n",
                    encoding="utf-8",
                )
                (m / "bone_coverage.vtp").write_text("<VTKFile/>", encoding="utf-8")
                (m / "thickness_manifest.json").write_text("{}", encoding="utf-8")

        with (
            patch.object(analysis_service, "run_stage", side_effect=fake_run_stage),
            patch.object(
                analysis_service,
                "validate_stage_prerequisites",
                side_effect=lambda side, stages, mode: mode or "ensemble",
            ),
            TestClient(server_app.app) as client,
        ):
            r_up = client.post(
                "/cases",
                files={"file": ("knee.nii.gz", _make_nifti_bytes(), "application/octet-stream")},
                data={"knee_side": "right"},
            )
            self.assertEqual(r_up.status_code, 201)
            cid = r_up.json()["case_id"]

            r_task = client.post(f"/cases/{cid}/tasks/analysis?seg_mode=ensemble")
            self.assertEqual(r_task.status_code, 202, r_task.text)
            tid = r_task.json()["task_id"]
            self.assertEqual(r_task.json()["seg_mode"], "ensemble")

            deadline = time.time() + 5.0
            status = None
            while time.time() < deadline:
                st = client.get(f"/tasks/{tid}").json()
                status = st["status"]
                if status in ("completed", "failed"):
                    break
                time.sleep(0.05)
            self.assertEqual(status, "completed")

            log_resp = client.get(f"/tasks/{tid}/log?tail=20")
            self.assertEqual(log_resp.status_code, 200)
            self.assertIn("RUNNING segmentation mode=ensemble", log_resp.json()["text"])

            listed = client.get("/cases").json()["cases"]
            self.assertEqual(len(listed), 1)
            self.assertEqual(listed[0]["case_id"], cid)
            self.assertEqual(listed[0]["seg_mode"], "ensemble")
            self.assertEqual(listed[0]["done"], ["segmentation", "registration", "morphometry"])

            # Simulate restart by clearing in-memory state.
            server_app.case_states.clear()
            server_app.tasks.clear()
            restored = server_app.restore_persisted_cases()
            self.assertEqual(restored, 1)

            self.assertEqual(client.get(f"/cases/{cid}").status_code, 200)
            metrics_resp = client.get(f"/cases/{cid}/metrics")
            self.assertEqual(metrics_resp.status_code, 200, metrics_resp.text)
            self.assertAlmostEqual(metrics_resp.json()["regions"]["ccMFC"]["FCL"], 5.0)
            self.assertEqual(client.get(f"/cases/{cid}/files/metrics").status_code, 200)

            summary_resp = client.get(f"/cases/{cid}/summary")
            self.assertEqual(summary_resp.status_code, 200, summary_resp.text)
            s_body = summary_resp.json()
            self.assertEqual(s_body["case_id"], cid)
            self.assertIn("spatial_biomarkers", s_body)
            self.assertIn("compartments", s_body)
            self.assertIn("areas", s_body)
            self.assertIn("risk", s_body)
            self.assertIn("healthy_reference", s_body)
            kl = s_body.get("kl_prediction")
            self.assertIsNotNone(kl)
            self.assertIn(kl["predicted_kl"], (0, 1, 2, 3, 4))
            self.assertIn("prob_kl_ge2", kl)
            self.assertIn("prob_kl_ge3", kl)
            self.assertEqual(len(kl["class_probabilities"]), 5)

            def fake_ensure_report(case_dir: Path):
                out = case_dir / "morphometry"
                pdf_p = out / "clinical_report.pdf"
                png_p = out / "clinical_report.png"
                pdf_p.write_bytes(b"%PDF-1.4\n%fake\n")
                png_p.write_bytes(b"\x89PNG\r\n\x1a\nfake")
                return pdf_p, png_p

            with patch.object(analysis_service, "ensure_clinical_report", side_effect=fake_ensure_report):
                r_pdf = client.get(f"/cases/{cid}/files/report_pdf")
                self.assertEqual(r_pdf.status_code, 200, r_pdf.text)
                self.assertTrue(r_pdf.content.startswith(b"%PDF-"))
                r_png = client.get(f"/cases/{cid}/files/report_png")
                self.assertEqual(r_png.status_code, 200, r_png.text)
                self.assertTrue(r_png.content.startswith(b"\x89PNG"))

    def test_delete_case(self):
        with TestClient(server_app.app) as client:
            r_up = client.post(
                "/cases",
                files={"file": ("del.nii.gz", _make_nifti_bytes(), "application/octet-stream")},
                data={"knee_side": "right"},
            )
            cid = r_up.json()["case_id"]
            self.assertTrue((self.data_dir / cid).is_dir())
            r_del = client.delete(f"/cases/{cid}")
            self.assertEqual(r_del.status_code, 200)
            self.assertEqual(r_del.json()["deleted"], cid)
            self.assertFalse((self.data_dir / cid).exists())
            self.assertEqual(client.get(f"/cases/{cid}").status_code, 404)

    def test_missing_template_and_invalid_seg_mode(self):
        with (
            patch.object(analysis_service, "discover_available_templates", return_value=["right"]),
            patch.object(
                analysis_service,
                "discover_segmentation_capabilities",
                return_value={
                    "nnunet_results": str(self.data_dir),
                    "dataset_id": "1",
                    "available_configs": ["2d"],
                    "available_modes": ["2d"],
                    "default_mode": "2d",
                },
            ),
            TestClient(server_app.app) as client,
        ):
            r_up = client.post(
                "/cases",
                files={"file": ("left.nii.gz", _make_nifti_bytes(), "application/octet-stream")},
                data={"knee_side": "left"},
            )
            cid = r_up.json()["case_id"]
            r_bad_mode = client.post(f"/cases/{cid}/tasks/segmentation?seg_mode=ensemble")
            self.assertEqual(r_bad_mode.status_code, 400)
            r_missing_tmpl = client.post(f"/cases/{cid}/tasks/analysis?seg_mode=2d")
            self.assertEqual(r_missing_tmpl.status_code, 400)


from app.server import analysis_service, seg_profile, segment_service, server_app, timing


class ServerHelpersTests(unittest.TestCase):
    def test_timed_logs_ok_and_failed(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "task.log"
            with timing.timed("step", log_path):
                pass
            with self.assertRaises(RuntimeError):
                with timing.timed("boom", log_path):
                    raise RuntimeError("failure")
            text = log_path.read_text(encoding="utf-8")
            self.assertIn("[timing] step ", text)
            self.assertIn(" ok", text)
            self.assertIn("[timing] boom ", text)
            self.assertIn(" failed", text)

    def test_profile_prediction_noop_when_disabled(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "seg.log"
            prev_profiler = sys.getprofile()
            with patch.dict("os.environ", {"KNEE_PROFILE_SEG": "0"}):
                with seg_profile.profile_prediction("2d", log_path):
                    self.assertIs(sys.getprofile(), prev_profiler)
            self.assertFalse(log_path.exists())

    def test_model_cache_reuse_in_memory_ensemble_and_eviction(self):
        from types import SimpleNamespace

        written = {}
        load_counts = {}
        fail_next = {"enabled": False}

        class _DummyReader:
            def read_images(self, paths):
                return np.zeros((1, 2, 2, 2), dtype=np.float32), {"fake": True}

            def write_seg(self, labels, target, properties):
                written["labels"] = labels.copy()
                Path(target).write_bytes(b"merged-seg")

        class _DummyService:
            def __init__(self, folder):
                cfg = Path(folder).name
                load_counts[cfg] = load_counts.get(cfg, 0) + 1
                probs = np.zeros((2, 2, 2, 2), dtype=np.float32)
                if cfg == "2d":
                    probs[0] = 0.2
                    probs[1] = 0.8
                else:
                    probs[0] = 0.6
                    probs[1] = 0.4
                self._probs = probs
                self.predictor = SimpleNamespace(
                    dataset_json={"labels": {"background": 0, "cartilage": 1}},
                    network=SimpleNamespace(parameters=lambda: iter([SimpleNamespace(device="cpu")])),
                    label_manager=SimpleNamespace(
                        convert_probabilities_to_segmentation=lambda p: np.argmax(p, axis=0).astype(np.uint8)
                    ),
                    plans_manager=SimpleNamespace(image_reader_writer_class=_DummyReader),
                )

            def predict_probabilities(self, raw):
                if fail_next["enabled"]:
                    raise RuntimeError("boom")
                return self._probs.copy()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            raw = base / "image_0000.nii.gz"
            raw.write_bytes(b"img")
            folders = {"2d": base / "2d", "3d_fullres": base / "3d_fullres"}
            log_path = base / "run.log"
            cache = segment_service.ModelCache()

            with (
                patch.object(segment_service, "NNUNetPredictorService", _DummyService),
                patch.dict("os.environ", {"KNEE_MEMORY_ENSEMBLE": "1", "KNEE_KEEP_MODELS_LOADED": "1"}),
            ):
                work1 = base / "work1"
                work1.mkdir()
                out1 = cache.predict(raw, folders, work1, log_path)
                self.assertTrue(out1.is_file())
                self.assertEqual(load_counts, {"2d": 1, "3d_fullres": 1})
                # Mean probs: class0=0.4, class1=0.6 -> argmax is all 1s.
                np.testing.assert_array_equal(written["labels"], np.ones((2, 2, 2), dtype=np.uint8))

                work2 = base / "work2"
                work2.mkdir()
                out2 = cache.predict(raw, folders, work2, log_path)
                self.assertTrue(out2.is_file())
                self.assertEqual(load_counts, {"2d": 1, "3d_fullres": 1})
                log_text = log_path.read_text(encoding="utf-8")
                self.assertIn("load 2d", log_text)
                self.assertIn("reuse 2d", log_text)

                fail_next["enabled"] = True
                work3 = base / "work3"
                work3.mkdir()
                with self.assertRaises(RuntimeError):
                    cache.predict(raw, folders, work3, log_path)
                self.assertNotIn(("2d", folders["2d"]), cache.models)
                self.assertIn(("3d_fullres", folders["3d_fullres"]), cache.models)

            fail_next["enabled"] = False
            with (
                patch.object(segment_service, "NNUNetPredictorService", _DummyService),
                patch.dict("os.environ", {"KNEE_MEMORY_ENSEMBLE": "1", "KNEE_KEEP_MODELS_LOADED": "0"}),
            ):
                work4 = base / "work4"
                work4.mkdir()
                out4 = cache.predict(raw, folders, work4, log_path)
                self.assertTrue(out4.is_file())
                self.assertEqual(cache.models, {})

    def test_morphometry_profile_flag_opt_in(self):
        required_outputs = (
            "MorphQuant.csv", "MorphQuant_Compartments.csv", "FCL_Areas.csv",
            "MorphQuant_meta.json", "femur_coverage.vtp", "tibia_coverage.vtp",
            "bone_coverage.vtp", "coverage_manifest.json",
            "femur_thickness.vtp", "tibia_thickness.vtp", "thickness_manifest.json",
        )
        recorded = []

        def fake_run_command(cmd, log_path, extra_env=None, prepend_paths=None):
            recorded.append(list(cmd))
            out_dir = Path(cmd[cmd.index("--output") + 1]).parent
            for name in required_outputs:
                (out_dir / name).write_text("ok", encoding="utf-8")

        with tempfile.TemporaryDirectory() as tmpdir:
            case_dir = Path(tmpdir)
            (case_dir / "case.json").write_text(json.dumps({"knee_side": "right"}), encoding="utf-8")
            log_path = case_dir / "task.log"
            with (
                patch.object(analysis_service, "validate_grid"),
                patch.object(analysis_service, "run_command", side_effect=fake_run_command),
            ):
                with patch.dict("os.environ", {}, clear=False):
                    import os
                    os.environ.pop("KNEE_PROFILE_MORPH", None)
                    analysis_service.run_stage(case_dir, "morphometry", log_path, models=None)
                with patch.dict("os.environ", {"KNEE_PROFILE_MORPH": "1"}):
                    analysis_service.run_stage(case_dir, "morphometry", log_path, models=None)

        self.assertEqual(len(recorded), 2)
        self.assertNotIn("--profile", recorded[0])
        self.assertIn("--profile", recorded[1])


if __name__ == "__main__":
    unittest.main()
