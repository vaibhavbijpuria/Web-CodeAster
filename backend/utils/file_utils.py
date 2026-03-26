"""Filesystem helpers for uploads, exports, atomic writes, and housekeeping."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import tempfile
import time
import zipfile
from collections.abc import Callable
from pathlib import Path
logger = logging.getLogger(__name__)

_UNSAFE_FILENAME = re.compile(r"[^A-Za-z0-9._\-]+")


def ensure_directory(path: str | Path) -> Path:
    """Create directory path if missing; return resolved :class:`Path`."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p.resolve()


def safe_filename(name: str, *, max_length: int = 180) -> str:
    """Sanitize a user-supplied filename for cross-platform storage."""
    base = name.replace("\\", "/").split("/")[-1]
    base = _UNSAFE_FILENAME.sub("_", base).strip("._")
    if not base:
        base = "file"
    if len(base) > max_length:
        stem, ext = os.path.splitext(base)
        base = stem[: max_length - len(ext)] + ext
    return base


def get_file_hash(path: str | Path, *, algorithm: str = "sha256") -> str:
    """Compute hex digest of file contents (streaming, constant memory)."""
    h = hashlib.new(algorithm)
    p = Path(path)
    with p.open("rb") as f:
        buf = bytearray(1024 * 1024)
        while True:
            n = f.readinto(buf)
            if not n:
                break
            h.update(buf[:n])
    return h.hexdigest()


def get_file_size(path: str | Path) -> str:
    """Human-readable size string for a file or directory."""
    p = Path(path)
    if p.is_file():
        return _format_bytes(p.stat().st_size)
    if p.is_dir():
        total = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
        return _format_bytes(total)
    return "0 B"


def _format_bytes(n: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    x = float(n)
    for u in units:
        if x < 1024.0 or u == units[-1]:
            return f"{x:.2f} {u}" if u != "B" else f"{int(x)} B"
        x /= 1024.0
    return f"{n} B"


def cleanup_temp_files(directory: str | Path, *, max_age_hours: float) -> int:
    """Delete files older than *max_age_hours* under *directory* (non-recursive)."""
    root = Path(directory)
    if not root.is_dir():
        return 0
    cutoff = time.time() - max_age_hours * 3600.0
    removed = 0
    for child in root.iterdir():
        try:
            if child.is_file() and child.stat().st_mtime < cutoff:
                child.unlink()
                removed += 1
        except OSError as exc:
            logger.warning("cleanup_temp_files: cannot remove %s: %s", child, exc)
    return removed


def zip_directory(directory: str | Path, output_path: str | Path) -> Path:
    """Zip all files under *directory* preserving relative paths."""
    src = Path(directory).resolve()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(src):
            for fn in files:
                fp = Path(root) / fn
                arc = fp.relative_to(src)
                zf.write(fp, arcname=str(arc))
    return out.resolve()


def unzip_file(zip_path: str | Path, output_directory: str | Path) -> Path:
    """Extract zip archive into *output_directory* (created if needed)."""
    dest = ensure_directory(output_directory)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest)
    return dest


def copy_with_progress(
    src: str | Path,
    dst: str | Path,
    callback: Callable[[int, int], None] | None = None,
    *,
    chunk_size: int = 1024 * 1024,
) -> Path:
    """Binary copy with optional progress ``callback(bytes_read, total_bytes)``."""
    s = Path(src)
    d = Path(dst)
    d.parent.mkdir(parents=True, exist_ok=True)
    total = s.stat().st_size if s.is_file() else 0
    read_so_far = 0
    with s.open("rb") as inf, d.open("wb") as outf:
        while True:
            chunk = inf.read(chunk_size)
            if not chunk:
                break
            outf.write(chunk)
            read_so_far += len(chunk)
            if callback:
                callback(read_so_far, total)
    return d.resolve()


def atomic_write(path: str | Path, content: bytes | str, *, encoding: str = "utf-8") -> Path:
    """Write file atomically via temp file + replace on same filesystem."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    text_mode = isinstance(content, str)
    fd, tmp = tempfile.mkstemp(dir=str(p.parent), prefix=".tmp_", text=text_mode)
    try:
        with os.fdopen(
            fd,
            "w" if text_mode else "wb",
            encoding=encoding if text_mode else None,
        ) as f:
            f.write(content)  # type: ignore[arg-type]
        os.replace(tmp, p)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return p.resolve()


__all__ = [
    "ensure_directory",
    "safe_filename",
    "get_file_hash",
    "get_file_size",
    "cleanup_temp_files",
    "zip_directory",
    "unzip_file",
    "copy_with_progress",
    "atomic_write",
]
