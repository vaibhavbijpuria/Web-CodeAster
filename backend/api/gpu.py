"""GPU status, benchmarking, and analysis compatibility endpoints."""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from aster.analysis_types import AnalysisTypeSpec, GLOBAL_REGISTRY
from config.database import DbSession
from gpu.gpu_manager import GPUManager
from models.database import Analysis

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/gpu", tags=["gpu"])


class BenchmarkRequest(BaseModel):
    size: int = Field(256, ge=32, le=4096, description="Matrix dimension for GEMM micro-benchmark")


def _manager(request: Request) -> GPUManager:
    mgr = getattr(request.app.state, "gpu_manager", None)
    if isinstance(mgr, GPUManager):
        return mgr
    return GPUManager()


@router.get("/status")
async def gpu_status(request: Request) -> dict[str, Any]:
    """GPU availability, active device, and memory snapshot."""
    mgr = _manager(request)
    available = mgr.is_available()
    mem = mgr.memory_status()
    return {
        "available": available,
        "memory": mem,
        "settings": {
            "gpu_enabled": getattr(request.app, None) and True,
        },
    }


@router.get("/devices")
async def gpu_devices(request: Request) -> dict[str, Any]:
    """Enumerate GPUs with index, name, and memory where known."""
    mgr = _manager(request)
    devs = mgr.list_devices()
    return {
        "count": len(devs),
        "devices": [
            {
                "index": d.index,
                "name": d.name,
                "total_memory_mb": d.total_memory_mb,
                "free_memory_mb": d.free_memory_mb,
            }
            for d in devs
        ],
    }


@router.post("/benchmark")
async def gpu_benchmark(request: Request, body: BenchmarkRequest | None = None) -> dict[str, Any]:
    """Run a quick CPU GEMM benchmark (GFLOPS order-of-magnitude)."""
    mgr = _manager(request)
    n = body.size if body else 256
    if not mgr.is_available():
        logger.info("GPU backend not available; running CPU numpy benchmark.")
    rng = np.random.default_rng(0)
    a = rng.standard_normal((n, n))
    b = rng.standard_normal((n, n))
    t0 = time.perf_counter()
    _ = a @ b
    dt = max(time.perf_counter() - t0, 1e-9)
    flops = 2.0 * (n**3)
    gflops = flops / dt / 1e9
    return {
        "mode": "numpy_cpu",
        "size": n,
        "seconds": dt,
        "gflops_est": gflops,
        "note": "GEMM on CPU via NumPy; install webaster_gpu for device timing.",
    }


def _spec_for_analysis_type(atype: str) -> AnalysisTypeSpec | None:
    try:
        return GLOBAL_REGISTRY.get(atype)
    except (KeyError, ValueError):
        return None


@router.get("/compatibility/{analysis_id}")
async def gpu_compatibility(analysis_id: str, request: Request, session: DbSession) -> dict[str, Any]:
    """Check whether an analysis is likely to benefit from GPU acceleration."""
    from uuid import UUID

    try:
        aid = UUID(analysis_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid analysis id") from exc
    a = await session.get(Analysis, aid)
    if a is None:
        raise HTTPException(status_code=404, detail="Analysis not found")
    spec = _spec_for_analysis_type(a.type)
    gpu_ok = bool(spec.gpu_compatible if spec else False)
    mgr = _manager(request)
    return {
        "analysis_id": str(a.id),
        "analysis_type": a.type,
        "gpu_recommended": gpu_ok and mgr.is_available(),
        "gpu_available": mgr.is_available(),
        "detail": spec.description if spec else "Unknown analysis type",
    }


__all__ = ["router"]
