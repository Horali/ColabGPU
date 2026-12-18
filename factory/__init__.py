"""Headless 24/7 Google Colab G4/A100/H100 autonomous GPU factory."""

from __future__ import annotations

from pathlib import Path

FACTORY_ROOT: Path = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH: Path = FACTORY_ROOT / "queue" / "g4_factory.sqlite3"
DEFAULT_LOGS_DIR: Path = FACTORY_ROOT / "logs"
DEFAULT_OUTPUTS_DIR: Path = FACTORY_ROOT / "outputs"
DEFAULT_CU_CAP: float = 1700.0
