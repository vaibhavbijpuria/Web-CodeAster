"""GPU detection and device metadata (optional `webaster_gpu`)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from config.settings import settings

logger = logging.getLogger(__name__)


@dataclass
class GPUInfo:
    """Summary of one compute device."""

    index: int
    name: str
    total_memory_mb: float | None
    free_memory_mb: float | None


class GPUManager:
    """Detect GPUs via optional native module; degrades gracefully without it."""

    def __init__(self) -> None:
        self._backend: Any | None = None
        try:
            import webaster_gpu  # type: ignore[import-not-found]

            self._backend = webaster_gpu
            logger.info("webaster_gpu loaded.")
        except ImportError:
            logger.info("webaster_gpu not installed; GPU features disabled.")

    def is_available(self) -> bool:
        if not settings.gpu_enabled:
            return False
        if self._backend is None:
            return False
        try:
            return bool(self._backend.is_available())
        except Exception as exc:
            logger.warning("GPU probe failed: %s", exc)
            return False

    def list_devices(self) -> list[GPUInfo]:
        if self._backend is None:
            return []
        try:
            raw = self._backend.list_devices()
            return [
                GPUInfo(
                    index=int(d.get("index", i)),
                    name=str(d.get("name", "unknown")),
                    total_memory_mb=d.get("total_memory_mb"),
                    free_memory_mb=d.get("free_memory_mb"),
                )
                for i, d in enumerate(raw)
            ]
        except Exception as exc:
            logger.warning("list_devices failed: %s", exc)
            return []

    def memory_status(self) -> dict[str, Any]:
        devs = self.list_devices()
        if not devs:
            return {"available": False, "devices": []}
        d = devs[settings.gpu_device_index]
        return {
            "available": True,
            "device": d.name,
            "total_memory_mb": d.total_memory_mb,
            "free_memory_mb": d.free_memory_mb,
        }
