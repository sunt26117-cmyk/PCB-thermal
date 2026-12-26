#!/usr/bin/env python3
"""BLDC PCB Thermal CAE v1.0.0 — Native 64-bit Desktop Launcher & Local Solver Server.

Runs the full FVM + Adaptive Thermal Submodeling solver natively on 64-bit Python
(NumPy / SciPy / optional Intel MKL Pardiso) and serves the existing 2D/3D web UI
inside a native desktop window (pywebview) or local browser on 127.0.0.1.
"""

from __future__ import annotations

import argparse
import gzip
import multiprocessing
import json
import mimetypes
import os
import secrets
import struct
import sys
import threading
import traceback
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

if __package__:
    from .runtime_status import working_set_bytes
else:
    from runtime_status import working_set_bytes

# Enable 64-bit native solver headroom before importing solver modules
os.environ.setdefault("PCB_THERMAL_NATIVE_64BIT", "1")
_default_threads = str(max(1, min(8, os.cpu_count() or 4)))
os.environ.setdefault("OMP_NUM_THREADS", _default_threads)
os.environ.setdefault("MKL_NUM_THREADS", _default_threads)
os.environ.setdefault("OPENBLAS_NUM_THREADS", _default_threads)

# MKL loads CPU-specific kernels at runtime, also in spawned solver workers.
if sys.platform == "win32" and os.environ.get("PCB_THERMAL_DISABLE_PARDISO") != "1":
    _mkl_dir = Path(sys._MEIPASS) if getattr(sys, "frozen", False) else Path(sys.prefix) / "Library" / "bin"
    _runtime = next(_mkl_dir.glob("mkl_rt*.dll"), None)
    if _runtime:
        _mkl_dll_handle = os.add_dll_directory(str(_mkl_dir))
        os.environ["PYPARDISO_MKL_RT"] = str(_runtime)

MAX_BODY_BYTES = 128 * 1024 * 1024  # 128 MB cap for large Gerber ZIP uploads
ALLOWED_SOLVE_PATHS = frozenset({"archive", "parts", "preview", "run", "submodel"})


def resolve_app_paths() -> dict[str, Path]:
    """Locate solver/, public/, and local Three.js assets in both source and PyInstaller frozen modes."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        base = Path(sys._MEIPASS).resolve()
    else:
        here = Path(__file__).resolve().parent
        if (here / "solver").is_dir() and (here / "public").is_dir():
            base = here
        elif (here.parent / "solver").is_dir() and (here.parent / "public").is_dir():
            base = here.parent
        else:
            base = here

    three_build = base / "vendor" / "three" / "build"
    three_addons = base / "vendor" / "three" / "addons"
    if not three_build.is_dir():
        three_build = base / "node_modules" / "three" / "build"
    if not three_addons.is_dir():
        three_addons = base / "node_modules" / "three" / "examples" / "jsm"

    return {
        "base": base,
        "solver": (base / "solver").resolve(),
        "public": (base / "public").resolve(),
        "three_build": three_build.resolve(),
        "three_addons": three_addons.resolve(),
    }


PATHS = resolve_app_paths()
if str(PATHS["solver"]) not in sys.path:
    sys.path.insert(0, str(PATHS["solver"]))

# Ensure modern JS module MIME types are registered on Windows registry-impaired machines
mimetypes.init()
mimetypes.add_type("application/javascript; charset=utf-8", ".js")
mimetypes.add_type("application/javascript; charset=utf-8", ".mjs")
mimetypes.add_type("text/css; charset=utf-8", ".css")
mimetypes.add_type("text/html; charset=utf-8", ".html")
mimetypes.add_type("application/json; charset=utf-8", ".json")
mimetypes.add_type("image/svg+xml", ".svg")


class _SolverRuntime:
    """Lazy-initialized, thread-safe wrapper around the native Python FVM solver."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loaded = False
        self._engine = None
        self._submodel = None
        self._archive = None
        self._parts = None
        self._backend = "SciPy SuperLU (64-bit)"

    def ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            import engine
            import submodel
            from intake import archive, parts
            from pcbthermal import fvm

            self._engine = engine
            self._submodel = submodel
            self._archive = archive
            self._parts = parts
            self._backend = fvm.solver_backend_name()
            self._loaded = True

    @property
    def backend_name(self) -> str:
        try:
            self.ensure_loaded()
            return self._backend
        except Exception as exc:
            return f"加载异常: {exc}"

    def dispatch(self, action: str, raw_body: bytes) -> tuple[bytes, bytes | None]:
        """Run a solver action and return (json_utf8_bytes, optional_float32_bytes)."""
        self.ensure_loaded()
        with self._lock:
            self._engine.LAST_FIELD_BYTES = None
            if action == "archive":
                value = self._archive(raw_body)
            else:
                payload = json.loads(raw_body.decode("utf-8"))
                if action == "parts":
                    value = self._parts(payload)
                elif action == "submodel":
                    value = self._submodel.run_submodel_ui(payload)
                elif action == "preview":
                    value = self._engine.run(payload, True)
                elif action == "run":
                    value = self._engine.run(payload, False)
                else:
                    raise ValueError(f"Unsupported solver action: {action}")

            field_bytes = self._engine.LAST_FIELD_BYTES
            self._engine.LAST_FIELD_BYTES = None
            json_bytes = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
            return json_bytes, field_bytes


def _solver_child(pipe):
    runtime = _SolverRuntime()
    try:
        while True:
            action, raw = pipe.recv()
            try:
                value = runtime.backend_name if action == '_backend' else runtime.dispatch(action, raw)
                pipe.send((True, value))
                del value
            except Exception as exc:
                if os.environ.get("PCB_THERMAL_DEBUG") == "1":
                    traceback.print_exc()
                pipe.send((False, str(exc) or type(exc).__name__))
            finally:
                del raw
    except (EOFError, OSError):
        pass
    finally:
        pipe.close()


class _ProcessRuntime:
    """One reusable worker. Only the HTTP thread owning the pipe reads or closes it."""

    def __init__(self):
        self.serial = threading.Lock()
        self.state = threading.Lock()
        self.worker = self.pipe = self.active = None
        self.closed = False
        self.jobs = {}
        self.early_cancels = {}
        self._backend = None

    def _discard(self):
        if self.worker is not None:
            if self.worker.is_alive():
                self.worker.terminate()
            self.worker.join()
            self.worker.close()
            self.pipe.close()
            self.worker = self.pipe = None

    def _start(self):
        if self.worker is None or not self.worker.is_alive():
            self._discard()
            ctx = multiprocessing.get_context('spawn')
            parent, child = ctx.Pipe()
            worker = ctx.Process(target=_solver_child, args=(child,), daemon=True)
            try:
                worker.start()
            except BaseException:
                parent.close()
                raise
            finally:
                child.close()
            self.worker, self.pipe = worker, parent

    def cancel(self, job):
        with self.state:
            if not job:
                return False
            if job not in self.jobs:
                # Cancel can arrive while another HTTP thread reads a large body.
                if len(self.early_cancels) >= 64:
                    self.early_cancels.pop(next(iter(self.early_cancels)))
                self.early_cancels[job] = True
                return False
            self.jobs[job] = True
            if job == self.active and self.worker and self.worker.is_alive():
                self.worker.terminate()
            return True

    def close(self):
        with self.state:
            self.closed = True
            if self.worker and self.worker.is_alive():
                self.worker.terminate()
        with self.serial, self.state:
            self._discard()

    def ensure_loaded(self):
        if self._backend is None:
            self._backend = self.dispatch('_backend', b'')

    @property
    def backend_name(self):
        self.ensure_loaded()
        return self._backend

    def dispatch(self, action, raw_body, job=''):
        job = job or secrets.token_hex(16)
        with self.state:
            if self.closed or job in self.jobs or len(self.jobs) >= 8:
                raise ValueError('Solver unavailable or duplicate job')
            self.jobs[job] = self.early_cancels.pop(job, False)
        with self.serial:
            try:
                with self.state:
                    if self.closed or self.jobs[job]:
                        raise ValueError('Solve cancelled')
                    self._start()
                    self.active = job
                try:
                    self.pipe.send((action, raw_body))
                    success, result = self.pipe.recv()
                except (EOFError, OSError) as exc:
                    with self.state:
                        cancelled = self.jobs[job] or self.closed
                        self._discard()
                    raise ValueError('Solve cancelled' if cancelled else
                                     'Solver process exited. Retry with a coarser mesh.') from exc
                with self.state:
                    if self.jobs[job]:
                        raise ValueError('Solve cancelled')
                    self.active = None
                if not success:
                    raise ValueError(result)
                return result
            finally:
                with self.state:
                    self.active = None
                    if self.jobs.pop(job):
                        self._discard()


def _safe_resolve_under(base_dir: Path, rel_url_path: str) -> Path | None:
    """Resolve a URL path strictly inside base_dir, rejecting path traversal."""
    unquoted = urllib.parse.unquote(rel_url_path).lstrip("/")
    if not unquoted or "\x00" in unquoted:
        return None
    candidate = (base_dir / unquoted).resolve()
    base_resolved = base_dir.resolve()
    try:
        candidate.relative_to(base_resolved)
    except ValueError:
        return None
    if not candidate.is_file():
        return None
    return candidate


def make_handler(runtime: _ProcessRuntime, session_token: str, port_holder: list[int]):
    class DesktopRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:
            if os.environ.get("PCB_THERMAL_DEBUG") == "1":
                super().log_message(fmt, *args)

        def _send_bytes(
            self,
            status: int,
            data: bytes,
            content_type: str,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def _send_json(self, status: int, obj: dict) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self._send_bytes(status, raw, "application/json; charset=utf-8")

        def _is_allowed_loopback_request(self) -> bool:
            port = port_holder[0]
            allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
            host = (self.headers.get("Host") or "").strip().lower()
            if host not in allowed_hosts:
                return False
            origin = (self.headers.get("Origin") or "").strip().lower()
            if origin and origin not in {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}:
                return False
            return True

        def do_GET(self) -> None:
            parsed = urllib.parse.urlsplit(self.path)
            route = parsed.path

            if route == "/health":
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "ok": True,
                        "service": "bldc-pcb-thermal-desktop",
                        "mode": "native-64bit",
                    },
                )
                return

            if route == "/api/runtime-status":
                valid = self._is_allowed_loopback_request() and secrets.compare_digest(
                    self.headers.get("X-Desktop-Token", ""), session_token)
                if not valid:
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "Invalid desktop session"})
                    return
                with runtime.state:
                    pid = runtime.worker.pid if runtime.worker and runtime.worker.is_alive() else None
                    active = bool(runtime.active)
                self._send_json(HTTPStatus.OK, dict(
                    launcher=working_set_bytes(os.getpid()), solver=working_set_bytes(pid),
                    solver_pid=pid, busy=active))
                return

            if route == "/api/native-info":
                if not self._is_allowed_loopback_request():
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden host/origin"})
                    return
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "native": True,
                        "version": "1.0.0",
                        "backend": runtime.backend_name,
                        "cpus": os.cpu_count() or 1,
                        "python": sys.version.split()[0],
                        "token": session_token,
                    },
                )
                return

            # Static asset routing with strict directory confinement
            target: Path | None = None
            if route == "/" or route == "/index.html":
                cand = PATHS["public"] / "index.html"
                target = cand if cand.is_file() else None
            elif route.startswith("/vendor/three/addons/"):
                target = _safe_resolve_under(PATHS["three_addons"], route[len("/vendor/three/addons/"):])
            elif route.startswith("/vendor/three/"):
                target = _safe_resolve_under(PATHS["three_build"], route[len("/vendor/three/"):])
            else:
                target = _safe_resolve_under(PATHS["public"], route)

            if target is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return

            ctype, _ = mimetypes.guess_type(str(target))
            if not ctype:
                ctype = "application/octet-stream"
            try:
                content = target.read_bytes()
            except OSError:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "File read error"})
                return
            self._send_bytes(HTTPStatus.OK, content, ctype)

        def do_POST(self) -> None:
            if not self._is_allowed_loopback_request():
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden host or origin"})
                return

            if self.headers.get("X-Requested-With") != "BLDC-Thermal-Desktop":
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Missing desktop request header"})
                return

            req_token = self.headers.get("X-Desktop-Token") or ""
            if not secrets.compare_digest(req_token, session_token):
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Invalid desktop session token"})
                return

            parsed = urllib.parse.urlsplit(self.path)
            if not parsed.path.startswith("/api/solve/"):
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Unknown endpoint"})
                return

            action = parsed.path[len("/api/solve/"):].strip("/")
            job = self.headers.get("X-Solver-Job", "")
            if action == "cancel":
                self._send_json(HTTPStatus.OK, {"cancelled": runtime.cancel(job)})
                return
            if action not in ALLOWED_SOLVE_PATHS:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Unknown solver action: {action}"})
                return

            try:
                length = int(self.headers.get("Content-Length") or "0")
            except ValueError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid Content-Length"})
                return

            if length < 0 or length > MAX_BODY_BYTES:
                self._send_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "Payload too large"})
                return

            raw_body = self.rfile.read(length) if length > 0 else b""
            if len(raw_body) != length:
                return

            try:
                json_bytes, field_bytes = runtime.dispatch(action, raw_body, job)
            except Exception as exc:
                if os.environ.get("PCB_THERMAL_DEBUG") == "1":
                    traceback.print_exc()
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            # Binary frame: [uint32LE json_len][json_utf8][raw_float32_field_bytes]
            header = struct.pack("<I", len(json_bytes))
            payload = header + json_bytes + (bytes(field_bytes) if field_bytes else b"")
            headers = {"Vary": "Accept-Encoding"}
            encodings = self.headers.get("Accept-Encoding", "").lower().split(",")
            if len(payload) >= 32768 and "gzip" in (e.strip() for e in encodings):
                packed = gzip.compress(payload, compresslevel=1)
                if len(packed) < len(payload):
                    payload = packed
                    headers["Content-Encoding"] = "gzip"
            self._send_bytes(HTTPStatus.OK, payload, "application/octet-stream", headers)

    return DesktopRequestHandler


class _DesktopServer(ThreadingHTTPServer):
    def shutdown(self):
        super().shutdown()
        self.server_close()

    def server_close(self):
        super().server_close()
        if hasattr(self, 'runtime'):
            self.runtime.close()


def start_server(port: int = 0) -> tuple[ThreadingHTTPServer, int, _ProcessRuntime]:
    runtime = _ProcessRuntime()
    session_token = secrets.token_urlsafe(24)
    port_holder = [port]
    handler_cls = make_handler(runtime, session_token, port_holder)
    server = _DesktopServer(("127.0.0.1", port), handler_cls)
    server.runtime = runtime
    actual_port = int(server.server_address[1])
    port_holder[0] = actual_port
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, actual_port, runtime


def main() -> None:
    parser = argparse.ArgumentParser(description="BLDC PCB Thermal CAE Native 64-bit Desktop")
    parser.add_argument("--port", type=int, default=0, help="Local 127.0.0.1 port (0 = auto)")
    parser.add_argument("--browser", action="store_true", help="Open in default web browser instead of desktop window")
    parser.add_argument("--headless", action="store_true", help="Run local HTTP server without opening a window/browser")
    args = parser.parse_args()

    server, actual_port, runtime = start_server(args.port)
    url = f"http://127.0.0.1:{actual_port}/"

    # Warm up solver imports in background so UI appears instantly while NumPy/SciPy load
    threading.Thread(target=runtime.ensure_loaded, daemon=True).start()

    print(f"BLDC PCB Thermal Native 64-bit server running at {url}")

    if args.headless:
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            pass
        finally:
            server.shutdown()
        return

    if not args.browser:
        try:
            import webview

            # pywebview disables file downloads by default on Windows. The
            # workbench's project/report exports use Blob downloads, so keep
            # that setting enabled for the native window.
            webview.settings['ALLOW_DOWNLOADS'] = True
            webview.create_window(
                "BLDC PCB Thermal CAE v1.0.0 — 原生 64 位高速求解版",
                url,
                width=1480,
                height=920,
                min_size=(1100, 720),
                text_select=True,
            )
            webview.start()
            server.shutdown()
            return
        except Exception as exc:
            print(f"[Info] Native window unavailable ({exc}); opening in default browser...")

    webbrowser.open(url)
    print("Press Ctrl+C in this window to stop the local solver server.")
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
