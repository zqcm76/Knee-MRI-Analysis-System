"""One-click launcher for BoneAnchor (FastAPI backend + PyQt5/VTK client).

Uses only the Python standard library so it can be run by either ``myenv`` or
``knee_ui`` (or any Python 3.10+ interpreter).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request

REPO_ROOT = Path(__file__).resolve().parent.parent
LOG_PATH = REPO_ROOT / "app" / "server" / "temp" / "launcher_server.log"
CLIENT_LOG_PATH = REPO_ROOT / "app" / "server" / "temp" / "launcher_client.log"

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
CREATE_NEW_PROCESS_GROUP = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)


def discover_conda_roots() -> list[Path]:
    """Return candidate Conda ``envs`` directories in priority order."""
    candidates: list[Path] = []

    conda_prefix = os.environ.get("CONDA_PREFIX")
    if conda_prefix:
        prefix_path = Path(conda_prefix)
        if prefix_path.parent.name.lower() == "envs":
            candidates.append(prefix_path.parent)
        else:
            candidates.append(prefix_path / "envs")

    exe_path = Path(sys.executable).resolve()
    for ancestor in exe_path.parents:
        if ancestor.name.lower() == "envs":
            candidates.append(ancestor)
            break

    home = Path.home()
    candidates.extend(
        [
            Path(r"D:\Anaconda\envs"),
            Path(r"D:\Miniconda3\envs"),
            Path(r"C:\ProgramData\Anaconda3\envs"),
            home / "anaconda3" / "envs",
            home / "miniconda3" / "envs",
        ]
    )

    seen: set[str] = set()
    unique: list[Path] = []
    for path in candidates:
        key = str(path).lower()
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def find_env_python(
    env_names: list[str],
    env_var: str,
    prefer_windowless: bool = False,
) -> Path | None:
    """Locate a Python executable from an env var override or Conda envs."""
    override = os.environ.get(env_var)
    if override:
        override_path = Path(override).expanduser()
        if override_path.is_file():
            return override_path

    exe_names = ["pythonw.exe", "python.exe"] if prefer_windowless else ["python.exe"]
    if os.name != "nt":
        exe_names = ["python", "python3"]

    for root in discover_conda_roots():
        for env_name in env_names:
            env_dir = root / env_name
            for exe_name in exe_names:
                candidate = env_dir / exe_name
                if candidate.is_file():
                    return candidate
                if os.name != "nt":
                    bin_candidate = env_dir / "bin" / exe_name
                    if bin_candidate.is_file():
                        return bin_candidate
    return None


def _is_loopback_url(url: str) -> bool:
    host = (urllib.parse.urlparse(url).hostname or "").strip().lower()
    return host in {"127.0.0.1", "localhost", "::1"}


def check_health(base_url: str, timeout: float = 1.5) -> dict[str, Any] | None:
    """Query ``GET {base_url}/health`` and return parsed JSON dict if healthy."""
    url = f"{base_url.rstrip('/')}/health"
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    opener = (
        urllib.request.build_opener(urllib.request.ProxyHandler({}))
        if _is_loopback_url(url)
        else urllib.request.build_opener()
    )
    try:
        with opener.open(req, timeout=timeout) as resp:
            if getattr(resp, "status", 200) != 200:
                return None
            payload = json.loads(resp.read().decode("utf-8"))
            return payload if isinstance(payload, dict) else None
    except (OSError, ValueError, urllib.error.URLError):
        return None


def terminate_process_tree(proc: subprocess.Popen[Any]) -> None:
    """Gracefully terminate a child process and kill its tree if needed."""
    if proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=3.0)
        return
    except Exception:
        pass

    if os.name == "nt":
        taskkill = shutil.which("taskkill") or "taskkill"
        try:
            subprocess.run(
                [taskkill, "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=CREATE_NO_WINDOW,
                check=False,
                timeout=5.0,
            )
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
    else:
        try:
            proc.kill()
        except Exception:
            pass

    try:
        proc.wait(timeout=3.0)
    except Exception:
        pass


def read_log_tail(path: Path, max_lines: int = 25) -> str:
    """Return the last ``max_lines`` lines from a UTF-8 log file."""
    if not path.is_file():
        return ""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(lines[-max_lines:])


def show_error(title: str, message: str, gui: bool) -> None:
    """Print error to stderr and optionally pop up a native Windows MessageBox."""
    print(f"[{title}] {message}", file=sys.stderr, flush=True)
    if gui and os.name == "nt":
        try:
            ctypes.windll.user32.MessageBoxW(0, message, title, 0x10)
        except Exception:
            pass


def _resolve_python_arg(value: str | None) -> Path | None:
    if not value:
        return None
    candidate = Path(value).expanduser()
    return candidate if candidate.is_file() else None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Launch BoneAnchor backend and desktop client."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Backend host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Backend port (default: 8000)")
    parser.add_argument(
        "--timeout",
        type=float,
        default=45.0,
        help="Seconds to wait for backend /health readiness (default: 45.0)",
    )
    parser.add_argument("--server-python", default=None, help="Explicit backend Python path")
    parser.add_argument("--client-python", default=None, help="Explicit client Python path")
    parser.add_argument(
        "--gui-errors",
        action="store_true",
        help="Show native Windows message boxes on errors and hide backend console.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved interpreter paths and health URL as JSON, then exit.",
    )
    parser.add_argument(
        "--no-client",
        action="store_true",
        help="Start backend, wait for /health, print JSON, shut down backend, and exit.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    base_url = f"http://{args.host}:{args.port}"

    if args.server_python:
        server_py = _resolve_python_arg(args.server_python)
    else:
        server_py = find_env_python(["myenv"], "KNEE_SERVER_PYTHON", prefer_windowless=False)
        if server_py is None:
            exe = Path(sys.executable)
            server_py = exe if exe.is_file() else None

    if args.client_python:
        client_py = _resolve_python_arg(args.client_python)
    else:
        # Prefer python.exe (with CREATE_NO_WINDOW when --gui-errors is set)
        # so tracebacks are captured in launcher_client.log instead of dropped by pythonw.exe.
        client_py = find_env_python(["knee_ui"], "KNEE_CLIENT_PYTHON", prefer_windowless=False)

    if args.dry_run:
        info = {
            "repo_root": str(REPO_ROOT),
            "health_url": f"{base_url}/health",
            "server_python": str(server_py) if server_py else None,
            "client_python": str(client_py) if client_py else None,
            "log_path": str(LOG_PATH),
            "client_log_path": str(CLIENT_LOG_PATH),
        }
        print(json.dumps(info, ensure_ascii=False, indent=2), flush=True)
        return 0 if (server_py is not None and client_py is not None) else 2

    if server_py is None or not server_py.is_file():
        show_error(
            "BoneAnchor 启动失败",
            (
                "未找到后端 Python 环境（myenv）。\n"
                "请确认已安装 D:\\Anaconda\\envs\\myenv，或设置环境变量 KNEE_SERVER_PYTHON 指向后端 python.exe。"
            ),
            gui=args.gui_errors,
        )
        return 1

    if not args.no_client and (client_py is None or not client_py.is_file()):
        show_error(
            "BoneAnchor 启动失败",
            (
                "未找到桌面客户端 Python 环境（knee_ui）。\n"
                "请先执行：\n"
                "  conda create -n knee_ui python=3.11 -y\n"
                "  D:\\Anaconda\\envs\\knee_ui\\python.exe -m pip install PyQt5 vtk numpy scipy nibabel requests\n"
                "或设置环境变量 KNEE_CLIENT_PYTHON 指向客户端 python.exe。"
            ),
            gui=args.gui_errors,
        )
        return 1

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    server_proc: subprocess.Popen[Any] | None = None
    log_handle = None

    try:
        health = check_health(base_url)
        if health is not None:
            print(f"[launcher] 检测到后端已在 {base_url} 运行，直接复用。", flush=True)
        else:
            print(f"[launcher] 正在使用 {server_py} 启动后端 ({base_url}) ...", flush=True)
            print(f"[launcher] 后端日志: {LOG_PATH}", flush=True)
            log_handle = open(LOG_PATH, "w", encoding="utf-8", errors="replace")

            server_cmd = [
                str(server_py),
                "-m",
                "uvicorn",
                "app.server.server_app:app",
                "--host",
                args.host,
                "--port",
                str(args.port),
            ]
            popen_kwargs: dict[str, Any] = {
                "cwd": str(REPO_ROOT),
                "stdout": log_handle,
                "stderr": subprocess.STDOUT,
            }
            if os.name == "nt":
                popen_kwargs["creationflags"] = (
                    CREATE_NO_WINDOW if args.gui_errors else CREATE_NEW_PROCESS_GROUP
                )

            server_proc = subprocess.Popen(server_cmd, **popen_kwargs)

            deadline = time.monotonic() + max(1.0, float(args.timeout))
            while True:
                if server_proc.poll() is not None:
                    log_handle.flush()
                    log_handle.close()
                    log_handle = None
                    tail = read_log_tail(LOG_PATH)
                    detail = f"\n\n最近日志 ({LOG_PATH}):\n{tail}" if tail else f"\n\n请查看日志：{LOG_PATH}"
                    show_error(
                        "BoneAnchor 后端启动失败",
                        f"后端进程提前退出（退出码 {server_proc.returncode}）。{detail}",
                        gui=args.gui_errors,
                    )
                    server_proc = None
                    return 1

                health = check_health(base_url)
                if health is not None:
                    break

                if time.monotonic() >= deadline:
                    log_handle.flush()
                    tail = read_log_tail(LOG_PATH)
                    detail = f"\n\n最近日志 ({LOG_PATH}):\n{tail}" if tail else f"\n\n请查看日志：{LOG_PATH}"
                    show_error(
                        "BoneAnchor 后端启动超时",
                        f"在 {args.timeout:.0f} 秒内未能连接到 {base_url}/health。{detail}",
                        gui=args.gui_errors,
                    )
                    return 1

                time.sleep(0.4)

            device = health.get("device", "unknown")
            default_mode = health.get("default_mode", "unknown")
            print(
                f"[launcher] 后端就绪 ({device}, mode={default_mode})。",
                flush=True,
            )

        if args.no_client:
            print(json.dumps(health, ensure_ascii=False), flush=True)
            return 0

        assert client_py is not None
        print(f"[launcher] 正在使用 {client_py} 启动桌面客户端 ...", flush=True)
        client_env = {
            **os.environ,
            "KNEE_SERVER_URL": base_url,
            "KNEE_MRI_SERVER_URL": base_url,
        }
        if _is_loopback_url(base_url):
            existing_no_proxy = client_env.get("NO_PROXY") or client_env.get("no_proxy") or ""
            entries = [e.strip() for e in existing_no_proxy.split(",") if e.strip()]
            for item in ("127.0.0.1", "localhost", "::1"):
                if item not in entries:
                    entries.append(item)
            client_env["NO_PROXY"] = ",".join(entries)
            client_env["no_proxy"] = ",".join(entries)
        client_popen_kwargs: dict[str, Any] = {
            "cwd": str(REPO_ROOT),
            "env": client_env,
        }
        client_log_handle = None
        if args.gui_errors:
            client_log_handle = open(
                CLIENT_LOG_PATH, "w", encoding="utf-8", errors="replace"
            )
            client_popen_kwargs["stdout"] = client_log_handle
            client_popen_kwargs["stderr"] = subprocess.STDOUT
            if os.name == "nt":
                client_popen_kwargs["creationflags"] = CREATE_NO_WINDOW
        try:
            client_proc = subprocess.Popen(
                [str(client_py), "-m", "app.client.launcher"],
                **client_popen_kwargs,
            )
            client_rc = int(client_proc.wait())
        finally:
            if client_log_handle is not None:
                try:
                    client_log_handle.flush()
                    client_log_handle.close()
                except Exception:
                    pass
        if client_rc != 0:
            code_label = (
                f"{client_rc} (0x{client_rc & 0xFFFFFFFF:08X})"
                if (client_rc < 0 or client_rc > 255)
                else str(client_rc)
            )
            tail = read_log_tail(CLIENT_LOG_PATH) if args.gui_errors else ""
            detail = (
                f"\n\n最近日志 ({CLIENT_LOG_PATH}):\n{tail}"
                if tail
                else (f"\n\n请查看日志：{CLIENT_LOG_PATH}" if args.gui_errors else "")
            )
            show_error(
                "BoneAnchor 客户端异常退出",
                f"桌面客户端异常退出（退出码 {code_label}）。{detail}",
                gui=args.gui_errors,
            )
        return client_rc
    finally:
        if server_proc is not None:
            print("[launcher] 正在停止本次启动的后端服务 ...", flush=True)
            terminate_process_tree(server_proc)
        if log_handle is not None:
            try:
                log_handle.close()
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
