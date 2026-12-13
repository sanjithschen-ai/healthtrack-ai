"""Web application settings, read from environment variables with safe defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from ml.src import config as ml_config

APP_DIR: Path = Path(__file__).resolve().parent
STATIC_DIR: Path = APP_DIR / "static"


@dataclass(frozen=True)
class Settings:
    """Runtime settings. Override with HEALTHTRACK_* environment variables."""

    db_path: Path
    artifacts_dir: Path
    host: str
    port: int


def get_settings() -> Settings:
    """Build settings from the environment."""
    return Settings(
        db_path=Path(os.getenv("HEALTHTRACK_DB_PATH",
                               ml_config.PROJECT_ROOT / "instance" / "healthtrack.db")),
        artifacts_dir=Path(os.getenv("HEALTHTRACK_ARTIFACTS_DIR", ml_config.ARTIFACTS_DIR)),
        host=os.getenv("HEALTHTRACK_HOST", "127.0.0.1"),
        port=int(os.getenv("HEALTHTRACK_PORT", "8000")),
    )
