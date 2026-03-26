"""Dispatch FE workloads to GPU engine when available."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from config.settings import settings
from gpu.gpu_fallback import run_cpu_fallback
from gpu.gpu_manager import GPUManager

logger = logging.getLogger(__name__)


class GPUSolver:
    """Bridge between API/job layer and optional GPU backend."""

    def __init__(self) -> None:
        self._mgr = GPUManager()
        self._backend = None
        try:
            import webaster_gpu  # type: ignore[import-not-found]

            self._backend = webaster_gpu
        except ImportError:
            pass

    async def solve(
        self,
        *,
        work_dir: Path,
        mesh_path: Path,
        config: dict[str, Any],
    ) -> dict[str, Any]:
        """Run analysis; prefer GPU when configured and healthy."""
        if self._mgr.is_available() and self._backend is not None:
            try:
                solver = getattr(self._backend, "solve_async", None) or getattr(
                    self._backend, "solve", None
                )
                if solver is None:
                    raise RuntimeError("No solve entry point on webaster_gpu")
                result = solver(
                    work_dir=str(work_dir),
                    mesh=str(mesh_path),
                    config=config,
                    device_index=settings.gpu_device_index,
                )
                if hasattr(result, "__await__"):
                    result = await result
                return {"mode": "gpu", "result": result}
            except Exception as exc:
                logger.warning("GPU solve failed, falling back: %s", exc)
        return await run_cpu_fallback(work_dir=work_dir, mesh_path=mesh_path, config=config)
