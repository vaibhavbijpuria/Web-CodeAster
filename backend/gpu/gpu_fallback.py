"""CPU / Code_Aster fallback when GPU is unavailable or fails."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


async def run_cpu_fallback(
    *,
    work_dir: Path,
    mesh_path: Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    """
    Placeholder for CPU-side execution path.

    Production deployments delegate to `aster.process_manager` and existing comm pipelines.
    """
    logger.info("CPU fallback for mesh=%s work_dir=%s", mesh_path, work_dir)
    return {
        "mode": "cpu",
        "status": "deferred",
        "detail": "Handled by Code_Aster worker",
        "mesh": str(mesh_path),
        "config_keys": list(config.keys()),
    }
