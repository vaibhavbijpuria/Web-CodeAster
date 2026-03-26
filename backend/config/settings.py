"""Pydantic settings loaded from environment and `.env` files."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _default_cors_origins() -> list[str]:
    return ["http://localhost:3000", "http://127.0.0.1:3000"]


class Settings(BaseSettings):
    """Central application configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Core
    app_name: str = "Web Code_Aster API"
    app_version: str = "0.1.0"
    debug: bool = False
    secret_key: str = Field(default="change-me-in-production", min_length=16)

    # Database (async SQLAlchemy + asyncpg)
    database_url: str = Field(
        default="postgresql+asyncpg://postgres:postgres@localhost:5432/codeaster",
        description="Async SQLAlchemy URL (postgresql+asyncpg://...)",
    )
    database_echo: bool = False
    database_pool_size: int = 10
    database_max_overflow: int = 20
    database_create_tables_on_startup: bool = False

    # Redis
    redis_url: str = Field(default="redis://localhost:6379/0")
    redis_max_connections: int = 50

    # Celery
    celery_broker_url: str | None = None
    celery_result_backend: str | None = None
    celery_task_default_queue: str = "codeaster"
    celery_worker_concurrency: int = 4

    # CORS — comma-separated or JSON array in env: CORS_ORIGINS
    cors_origins: list[str] = Field(default_factory=_default_cors_origins)

    # Paths
    aster_root: Path = Field(default=Path("/opt/aster"))
    upload_dir: Path = Field(default=Path("./data/uploads"))
    project_dir: Path = Field(default=Path("./data/projects"))
    temp_dir: Path = Field(default=Path("./data/tmp"))
    log_dir: Path = Field(default=Path("./data/logs"))

    # GPU
    gpu_enabled: bool = True
    gpu_device_index: int = 0
    gpu_memory_fraction: float = Field(default=0.9, ge=0.0, le=1.0)

    # Auth / tokens (optional extensions)
    access_token_expire_minutes: int = 60
    algorithm: str = "HS256"

    @field_validator("cors_origins", mode="before")
    @classmethod
    def parse_cors_origins(cls, v: Any) -> list[str]:
        if v is None:
            return _default_cors_origins()
        if isinstance(v, list):
            return [str(x).strip() for x in v if str(x).strip()]
        if isinstance(v, str):
            s = v.strip()
            if not s:
                return _default_cors_origins()
            if s.startswith("["):
                try:
                    data = json.loads(s)
                    if isinstance(data, list):
                        return [str(x).strip() for x in data]
                except json.JSONDecodeError:
                    pass
            return [part.strip() for part in s.split(",") if part.strip()]
        return _default_cors_origins()

    @field_validator(
        "upload_dir",
        "project_dir",
        "temp_dir",
        "log_dir",
        "aster_root",
        mode="before",
    )
    @classmethod
    def coerce_path(cls, v: Any) -> Path:
        return Path(v) if not isinstance(v, Path) else v

    def model_post_init(self, __context: Any) -> None:
        if self.celery_broker_url is None:
            object.__setattr__(self, "celery_broker_url", self.redis_url)
        if self.celery_result_backend is None:
            object.__setattr__(self, "celery_result_backend", self.redis_url)

    def ensure_directories(self) -> None:
        """Create base data directories if missing."""
        for p in (self.upload_dir, self.project_dir, self.temp_dir, self.log_dir):
            p.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    """Cached settings singleton for import-time use."""
    return Settings()


settings = get_settings()
