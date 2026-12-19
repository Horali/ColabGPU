"""ThreadingHTTPServer + SSE streaming endpoints for the ColabGPU live dashboard."""

from __future__ import annotations

import argparse
import errno
import json
import os
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import parse_qs, urlparse

from .. import DEFAULT_CU_CAP
from . import DEFAULT_DASHBOARD_HOST, DEFAULT_DASHBOARD_PORT
from .parsers import resolve_factory_root
from .service import DashboardService

_STATIC_DIR = Path(__file__).resolve().parent / "static"
_STATIC_ASSETS: dict[str, str] = {
    "app.css": "text/css; charset=utf-8",
    "app.js": "application/javascript; charset=utf-8",
}


class PortInUseError(OSError):
    """Raised cleanly when the requested bind port is already occupied."""


class DashboardHTTPServer(ThreadingHTTPServer):
    """Threaded HTTP server holding a shared read-only ``DashboardService``."""

    # On Windows, SO_REUSEADDR permits silently co-binding an already-listening port.
    # Disable it on Windows so busy ports raise WSAEADDRINUSE (10048) immediately.
    allow_reuse_address = os.name != "nt"
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        service: DashboardService,
        *,
        verbose: bool = False,
    ) -> None:
        self.service = service
        self.verbose = bool(verbose)
        self.stop_event = threading.Event()
        super().__init__(server_address, DashboardRequestHandler)


class DashboardRequestHandler(BaseHTTPRequestHandler):
    """Request handler serving static UI assets, JSON APIs, and SSE log/snapshot streams."""

    protocol_version = "HTTP/1.1"

    def handle_one_request(self) -> None:
        try:
            super().handle_one_request()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True

    def log_message(self, fmt: str, *args: Any) -> None:
        if getattr(self.server, "verbose", False):
            super().log_message(fmt, *args)

    def _send_bytes(self, status: int, content_type: str, data: bytes, extra_headers: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)
        self.close_connection = True

    def _send_json(self, status: int, payload: Any) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", raw)

    def _serve_sse(self, query: dict[str, list[str]]) -> None:
        srv: DashboardHTTPServer = self.server  # type: ignore[assignment]
        log_source = (query.get("log") or ["active"])[0]
        window = (query.get("window") or ["24h"])[0]
        raw_interval = (query.get("interval") or ["2.5"])[0]
        try:
            interval_s = max(0.15, min(10.0, float(raw_interval)))
        except ValueError:
            interval_s = 2.5

        try:
            init_log = srv.service.get_logs(source=log_source, tail=220)
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        except FileNotFoundError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
            return

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        def _emit(event: str, data: Any) -> None:
            encoded = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
            msg = f"event: {event}\ndata: {encoded}\n\n".encode("utf-8")
            self.wfile.write(msg)
            self.wfile.flush()

        last_offset = int(init_log.get("offset") or 0)
        last_path_name = init_log.get("path_name")
        try:
            _emit("snapshot", srv.service.get_snapshot(telemetry_window=window))
            _emit("log_init", init_log)
            while not srv.stop_event.is_set():
                if srv.stop_event.wait(interval_s):
                    break
                _emit("snapshot", srv.service.get_snapshot(telemetry_window=window))
                evt_type, log_payload = srv.service.get_log_delta(log_source, last_offset, last_path_name)
                last_offset = int(log_payload.get("offset") or 0)
                last_path_name = log_payload.get("path_name")
                if evt_type == "log_init" or log_payload.get("lines"):
                    _emit(evt_type, log_payload)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            return
        except (ValueError, FileNotFoundError):
            return

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        route = parsed.path
        query = parse_qs(parsed.query)
        srv: DashboardHTTPServer = self.server  # type: ignore[assignment]

        if route in ("/", "/index.html"):
            index_path = _STATIC_DIR / "index.html"
            if not index_path.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "index.html missing"})
                return
            self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", index_path.read_bytes())
            return

        if route.startswith("/static/"):
            name = route[len("/static/") :]
            mime = _STATIC_ASSETS.get(name)
            if not mime:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "asset not found"})
                return
            asset_path = _STATIC_DIR / name
            if not asset_path.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "asset missing"})
                return
            self._send_bytes(HTTPStatus.OK, mime, asset_path.read_bytes())
            return

        if route == "/favicon.ico":
            self._send_bytes(HTTPStatus.NO_CONTENT, "image/x-icon", b"")
            return

        if route == "/api/health":
            host, port = srv.server_address[0], srv.server_address[1]
            self._send_json(
                HTTPStatus.OK,
                {
                    "ok": True,
                    "service": "colabgpu-dashboard",
                    "read_only": True,
                    "factory_root": str(srv.service.factory_root),
                    "host": str(host),
                    "port": int(port),
                    "uptime_s": round(max(0.0, time.monotonic() - srv.service.started_monotonic), 1),
                },
            )
            return

        if route == "/api/snapshot":
            window = (query.get("window") or ["24h"])[0]
            self._send_json(HTTPStatus.OK, srv.service.get_snapshot(telemetry_window=window))
            return

        if route == "/api/logs":
            source = (query.get("source") or ["active"])[0]
            raw_tail = (query.get("tail") or ["220"])[0]
            try:
                tail = max(1, min(1000, int(raw_tail)))
            except ValueError:
                tail = 220
            try:
                payload = srv.service.get_logs(source=source, tail=tail)
            except ValueError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            except FileNotFoundError as exc:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                return
            self._send_json(HTTPStatus.OK, payload)
            return

        if route == "/api/stream":
            self._serve_sse(query)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {route}"})


def create_server(
    host: str = DEFAULT_DASHBOARD_HOST,
    port: int = DEFAULT_DASHBOARD_PORT,
    *,
    service: DashboardService | None = None,
    factory_root: str | Path | None = None,
    cu_cap: float = DEFAULT_CU_CAP,
    wsl_poll_interval_s: float = 25.0,
    enable_wsl: bool = True,
    verbose: bool = False,
) -> DashboardHTTPServer:
    """Create a ``DashboardHTTPServer`` and raise a clear ``PortInUseError`` if the port is busy."""
    svc = service or DashboardService(
        resolve_factory_root(factory_root),
        cu_cap=cu_cap,
        wsl_poll_interval_s=wsl_poll_interval_s,
        enable_wsl=enable_wsl,
    )
    try:
        return DashboardHTTPServer((host, int(port)), svc, verbose=verbose)
    except OSError as exc:
        win_err = getattr(exc, "winerror", None)
        if exc.errno in (errno.EADDRINUSE, errno.EACCES) or win_err in (10048, 10013):
            raise PortInUseError(
                f"Port {port} on {host} is already in use by another process. "
                "Choose a free port with --port <other_port>."
            ) from exc
        raise


def _emit_line(message: str, *, log_file: Path | None = None, stderr: bool = False) -> None:
    if log_file is not None:
        try:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            with log_file.open("a", encoding="utf-8") as fh:
                fh.write(message + "\n")
        except OSError:
            pass
    stream = sys.stderr if stderr else sys.stdout
    if stream is not None:
        try:
            print(message, file=stream, flush=True)
        except OSError:
            pass


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Live read-only web dashboard for the ColabGPU factory.")
    parser.add_argument("--host", default=DEFAULT_DASHBOARD_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_DASHBOARD_PORT)
    parser.add_argument("--factory-root", default=None, help="Path to main ColabGPU checkout (auto-resolves worktrees).")
    parser.add_argument("--cu-cap", type=float, default=DEFAULT_CU_CAP)
    parser.add_argument("--wsl-poll-s", type=float, default=25.0)
    parser.add_argument("--no-wsl", action="store_true", help="Disable read-only WSL colab sessions/usage polling.")
    parser.add_argument("--log-file", default=None, help="Optional UTF-8 startup/error log file path (useful under pythonw.exe).")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    log_path = Path(args.log_file) if args.log_file else None
    if log_path is not None:
        try:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text("", encoding="utf-8")
        except OSError:
            pass

    try:
        server = create_server(
            host=args.host,
            port=args.port,
            factory_root=args.factory_root,
            cu_cap=args.cu_cap,
            wsl_poll_interval_s=args.wsl_poll_s,
            enable_wsl=not args.no_wsl,
            verbose=args.verbose,
        )
    except PortInUseError as exc:
        _emit_line(f"ERROR: {exc}", log_file=log_path, stderr=True)
        return 2

    server.service.start_background_poller()
    host, port = server.server_address[0], server.server_address[1]
    _emit_line(
        f"ColabGPU Dashboard running at http://{host}:{port} "
        f"(read-only root: {server.service.factory_root})",
        log_file=log_path,
    )
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop_event.set()
        server.service.stop()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
