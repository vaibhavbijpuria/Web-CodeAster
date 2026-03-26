"""Spawn and monitor Code_Aster / as_run processes."""

from __future__ import annotations

import asyncio
import logging
import os
import signal
from pathlib import Path
from typing import IO

logger = logging.getLogger(__name__)


class CodeAsterProcessManager:
    """Run `as_run` (or `code_aster`) with logging and graceful termination."""

    def __init__(
        self,
        *,
        aster_root: Path,
        work_dir: Path,
        log_file: Path,
        executable: str | None = None,
    ) -> None:
        self.aster_root = Path(aster_root)
        self.work_dir = Path(work_dir)
        self.log_file = Path(log_file)
        self.executable = executable or os.environ.get("CODE_ASTER_BIN", "as_run")

    async def run_comm(
        self,
        comm_path: Path,
        *,
        timeout: float | None = None,
        out_pid: list[int] | None = None,
    ) -> int:
        """
        Execute Code_Aster on the given `.comm` file.

        Returns process return code. If the binary is missing, logs and returns 127.
        """
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.log_file.parent.mkdir(parents=True, exist_ok=True)

        cmd = [self.executable, str(comm_path.resolve())]
        env = os.environ.copy()
        env.setdefault("ASTER_ROOT", str(self.aster_root))

        proc: asyncio.subprocess.Process | None = None
        log_fp: IO[str] | None = None
        try:
            log_fp = self.log_file.open("w", encoding="utf-8")
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=self.work_dir,
                env=env,
                stdout=log_fp,
                stderr=asyncio.subprocess.STDOUT,
            )
            if out_pid is not None and proc.pid is not None:
                out_pid.append(int(proc.pid))
            try:
                if timeout:
                    await asyncio.wait_for(proc.wait(), timeout=timeout)
                else:
                    await proc.wait()
            except asyncio.TimeoutError:
                logger.error("Code_Aster timeout, killing pid=%s", proc.pid)
                await self._terminate(proc)
                return -9
            rc = proc.returncode or 0
            logger.info("Code_Aster finished rc=%s", rc)
            return int(rc)
        except FileNotFoundError:
            msg = f"Executable not found: {self.executable} (set CODE_ASTER_BIN)\n"
            self.log_file.write_text(msg, encoding="utf-8")
            logger.warning(msg.strip())
            return 127
        finally:
            if log_fp is not None:
                log_fp.close()

    async def _terminate(self, proc: asyncio.subprocess.Process) -> None:
        if proc.returncode is not None:
            return
        try:
            proc.send_signal(signal.SIGTERM)
            await asyncio.wait_for(proc.wait(), timeout=30)
        except asyncio.TimeoutError:
            proc.kill()
