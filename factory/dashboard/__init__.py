"""Read-only live web dashboard for the ColabGPU factory."""

from __future__ import annotations

DEFAULT_DASHBOARD_HOST: str = "127.0.0.1"
DEFAULT_DASHBOARD_PORT: int = 8797

from .parsers import resolve_factory_root
from .server import PortInUseError, create_server, main
from .service import DashboardService

__all__ = [
    "DEFAULT_DASHBOARD_HOST",
    "DEFAULT_DASHBOARD_PORT",
    "DashboardService",
    "PortInUseError",
    "create_server",
    "main",
    "resolve_factory_root",
]
