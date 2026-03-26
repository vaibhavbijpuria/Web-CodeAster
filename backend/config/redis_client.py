"""Redis async connection pool singleton."""

from __future__ import annotations

import logging

import redis.asyncio as redis
from redis.asyncio.connection import ConnectionPool

from config.settings import settings

logger = logging.getLogger(__name__)

_pool: ConnectionPool | None = None


def get_redis_pool() -> ConnectionPool:
    """Return a shared Redis connection pool."""
    global _pool
    if _pool is None:
        _pool = ConnectionPool.from_url(
            settings.redis_url,
            max_connections=settings.redis_max_connections,
            decode_responses=False,
        )
        logger.debug("Redis connection pool created.")
    return _pool


async def get_redis() -> redis.Redis:
    """Async Redis client using the shared pool."""
    return redis.Redis(connection_pool=get_redis_pool())


async def close_redis_pool() -> None:
    """Disconnect the pool (call on app shutdown)."""
    global _pool
    if _pool is not None:
        await _pool.disconnect()
        _pool = None
        logger.info("Redis pool disconnected.")


async def redis_ping() -> bool:
    """Return True if Redis responds to PING."""
    client = await get_redis()
    try:
        pong = await client.ping()
        return bool(pong)
    except Exception as exc:
        logger.warning("Redis ping failed: %s", exc)
        return False
    finally:
        await client.aclose()
