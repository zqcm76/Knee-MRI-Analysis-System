"""Unit and smoke tests for app.start_studio one-click launcher."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app import start_studio


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _is_port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


class _HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            body = json.dumps({"status": "ok", "device": "cpu"}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


class TestStartStudio(unittest.TestCase):
    def test_find_env_python_env_var_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_py = Path(tmpdir) / "python.exe"
            fake_py.write_text("", encoding="utf-8")
            with patch.dict(os.environ, {"KNEE_TEST_PYTHON": str(fake_py)}):
                found = start_studio.find_env_python(
                    ["nonexistent_env"], "KNEE_TEST_PYTHON"
                )
            self.assertEqual(found, fake_py)

    def test_find_env_python_missing_returns_none(self) -> None:
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("KNEE_TEST_MISSING_PY", None)
            with patch.object(start_studio, "discover_conda_roots", return_value=[]):
                found = start_studio.find_env_python(
                    ["definitely_not_an_env"], "KNEE_TEST_MISSING_PY"
                )
            self.assertIsNone(found)

    def test_check_health_unreachable_and_ok(self) -> None:
        dead_port = _find_free_port()
        self.assertIsNone(
            start_studio.check_health(f"http://127.0.0.1:{dead_port}", timeout=0.4)
        )

        server = HTTPServer(("127.0.0.1", 0), _HealthHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            payload = start_studio.check_health(f"http://127.0.0.1:{port}", timeout=1.0)
            self.assertIsInstance(payload, dict)
            self.assertEqual(payload.get("status"), "ok")
            self.assertEqual(payload.get("device"), "cpu")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)

    def test_dry_run_cli_outputs_valid_json(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "app" / "start_studio.py"),
                "--dry-run",
                "--server-python",
                sys.executable,
                "--client-python",
                sys.executable,
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        data = json.loads(proc.stdout)
        self.assertEqual(data.get("server_python"), sys.executable)
        self.assertEqual(data.get("client_python"), sys.executable)
        self.assertIn("/health", data.get("health_url", ""))

    def test_no_client_smoke_starts_and_cleans_up_server(self) -> None:
        port = 18765
        if _is_port_open("127.0.0.1", port):
            port = _find_free_port()

        proc = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "app" / "start_studio.py"),
                "--no-client",
                "--port",
                str(port),
                "--timeout",
                "45",
                "--server-python",
                sys.executable,
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stdout={proc.stdout}\nstderr={proc.stderr}")
        json_lines = [line for line in proc.stdout.splitlines() if line.strip().startswith("{")]
        self.assertTrue(json_lines, msg=f"Expected health JSON in stdout: {proc.stdout}")
        health = json.loads(json_lines[-1])
        self.assertEqual(health.get("status"), "ok")
        self.assertIn("device", health)
        self.assertFalse(
            _is_port_open("127.0.0.1", port),
            msg=f"Expected port {port} to be closed after start_studio exited.",
        )


if __name__ == "__main__":
    unittest.main()
