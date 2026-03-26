"""Redis-backed notifications, optional webhooks, and SMTP alerts."""

from __future__ import annotations

import json
import logging
import smtplib
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from email.message import EmailMessage
from typing import Any

import httpx
import redis

from config.settings import settings

logger = logging.getLogger(__name__)

_NOTIFICATION_CHANNEL = "app:notifications"
_ALERT_CHANNEL = "app:alerts"
_USER_KEY = "notifications:user:{user_id}"


@dataclass(frozen=True)
class NotificationEnvelope:
    """Structured payload stored in Redis lists and pub/sub channels."""

    id: str
    ts: str
    kind: str
    payload: dict[str, Any]

    def to_json(self) -> str:
        return json.dumps(
            {
                "id": self.id,
                "ts": self.ts,
                "kind": self.kind,
                "payload": self.payload,
            },
            default=str,
        )

    @classmethod
    def from_json(cls, raw: str) -> NotificationEnvelope:
        data = json.loads(raw)
        return cls(
            id=str(data["id"]),
            ts=str(data["ts"]),
            kind=str(data["kind"]),
            payload=dict(data.get("payload", {})),
        )


def _redis() -> redis.Redis:
    return redis.Redis.from_url(settings.redis_url, decode_responses=True)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def send_job_update(
    job_id: uuid.UUID,
    status: str,
    progress: float,
    message: str,
    *,
    extra: dict[str, Any] | None = None,
) -> None:
    """Publish a job progress envelope to Redis (pub/sub + short-lived list)."""
    env = NotificationEnvelope(
        id=str(uuid.uuid4()),
        ts=_now_iso(),
        kind="job_update",
        payload={
            "job_id": str(job_id),
            "status": status,
            "progress": float(progress),
            "message": message,
            **(extra or {}),
        },
    )
    try:
        r = _redis()
        r.publish(_NOTIFICATION_CHANNEL, env.to_json())
        r.lpush("notifications:recent", env.to_json())
        r.ltrim("notifications:recent", 0, 499)
        r.expire("notifications:recent", 86400 * 7)
    except redis.RedisError as exc:
        logger.warning("send_job_update Redis failed: %s", exc)


def send_analysis_complete(analysis_id: uuid.UUID, success: bool, *, detail: str | None = None) -> None:
    """Notify subscribers that an analysis finished."""
    env = NotificationEnvelope(
        id=str(uuid.uuid4()),
        ts=_now_iso(),
        kind="analysis_complete",
        payload={
            "analysis_id": str(analysis_id),
            "success": bool(success),
            "detail": detail or "",
        },
    )
    try:
        r = _redis()
        r.publish(_NOTIFICATION_CHANNEL, env.to_json())
        r.lpush("notifications:recent", env.to_json())
        r.ltrim("notifications:recent", 0, 499)
    except redis.RedisError as exc:
        logger.warning("send_analysis_complete Redis failed: %s", exc)
    _maybe_webhook("analysis_complete", env.payload)
    if not success:
        _maybe_smtp(
            subject=f"[Code_Aster] Analysis failed {analysis_id}",
            body=json.dumps(env.payload, indent=2),
        )


def send_system_alert(level: str, message: str, *, meta: dict[str, Any] | None = None) -> None:
    """Broadcast a system-wide alert (ops)."""
    env = NotificationEnvelope(
        id=str(uuid.uuid4()),
        ts=_now_iso(),
        kind="system_alert",
        payload={"level": level, "message": message, **(meta or {})},
    )
    try:
        r = _redis()
        r.publish(_ALERT_CHANNEL, env.to_json())
        r.lpush("notifications:alerts", env.to_json())
        r.ltrim("notifications:alerts", 0, 199)
    except redis.RedisError as exc:
        logger.warning("send_system_alert Redis failed: %s", exc)
    _maybe_webhook("system_alert", env.payload)
    if level.upper() in ("ERROR", "CRITICAL"):
        _maybe_smtp(subject=f"[Code_Aster] {level.upper()} alert", body=message)


def get_notifications(user_id: uuid.UUID, since: datetime | None = None) -> list[dict[str, Any]]:
    """Return recent notifications for a user (stored per-user list in Redis)."""
    try:
        r = _redis()
        key = _USER_KEY.format(user_id=user_id)
        raw_items = r.lrange(key, 0, 199)
    except redis.RedisError as exc:
        logger.warning("get_notifications Redis failed: %s", exc)
        return []
    out: list[dict[str, Any]] = []
    for raw in raw_items:
        try:
            env = NotificationEnvelope.from_json(raw)
            if since:
                ts = datetime.fromisoformat(env.ts.replace("Z", "+00:00"))
                if ts < since.replace(tzinfo=timezone.utc):
                    continue
            out.append(json.loads(env.to_json()))
        except (json.JSONDecodeError, KeyError, ValueError) as exc:
            logger.debug("skip bad notification: %s", exc)
    return out


def append_user_notification(user_id: uuid.UUID, envelope: NotificationEnvelope) -> None:
    """Append a notification to the user's list (internal helper)."""
    try:
        r = _redis()
        key = _USER_KEY.format(user_id=user_id)
        r.lpush(key, envelope.to_json())
        r.ltrim(key, 0, 199)
        r.expire(key, 86400 * 30)
    except redis.RedisError as exc:
        logger.warning("append_user_notification failed: %s", exc)


def _webhook_url() -> str | None:
    import os

    return os.environ.get("NOTIFICATION_WEBHOOK_URL")


def _maybe_webhook(event: str, payload: dict[str, Any]) -> None:
    url = _webhook_url()
    if not url:
        return
    body = {"event": event, "payload": payload, "ts": _now_iso()}
    try:
        with httpx.Client(timeout=10.0) as client:
            r = client.post(url, json=body)
            r.raise_for_status()
    except Exception as exc:  # noqa: BLE001
        logger.warning("webhook post failed: %s", exc)


def _smtp_settings() -> dict[str, Any]:
    import os

    return {
        "host": os.environ.get("SMTP_HOST"),
        "port": int(os.environ.get("SMTP_PORT", "587")),
        "user": os.environ.get("SMTP_USER"),
        "password": os.environ.get("SMTP_PASSWORD"),
        "from_addr": os.environ.get("SMTP_FROM", "noreply@localhost"),
        "to_addr": os.environ.get("SMTP_TO"),
        "use_tls": os.environ.get("SMTP_TLS", "1") not in ("0", "false", "False"),
    }


def _maybe_smtp(*, subject: str, body: str) -> None:
    cfg = _smtp_settings()
    if not cfg["host"] or not cfg["to_addr"]:
        return
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = cfg["from_addr"]
    msg["To"] = cfg["to_addr"]
    msg.set_content(body)
    try:
        if cfg["use_tls"]:
            with smtplib.SMTP(cfg["host"], cfg["port"], timeout=20) as smtp:
                smtp.starttls()
                if cfg["user"] and cfg["password"]:
                    smtp.login(cfg["user"], cfg["password"])
                smtp.send_message(msg)
        else:
            with smtplib.SMTP(cfg["host"], cfg["port"], timeout=20) as smtp:
                if cfg["user"] and cfg["password"]:
                    smtp.login(cfg["user"], cfg["password"])
                smtp.send_message(msg)
    except Exception as exc:  # noqa: BLE001
        logger.warning("SMTP notification failed: %s", exc)


__all__ = [
    "NotificationEnvelope",
    "send_job_update",
    "send_analysis_complete",
    "send_system_alert",
    "get_notifications",
    "append_user_notification",
]
