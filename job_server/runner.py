"""Asyncio background job queue runner with real-time progress parsing and SSE pub/sub."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import time
from collections import deque
from typing import Any

from job_server.db import PROJECT_ROOT, TAIL_MAX_CHARS, JobDatabase, utc_now_iso

PROGRESS_PREFIX = "@@PROGRESS "
RESULT_PREFIX = "@@RESULT "
STREAM_READ_LIMIT = 1024 * 1024  # 1 MiB per line


def get_default_concurrency() -> int:
    raw = os.environ.get("JOB_SERVER_CONCURRENCY", "1")
    try:
        val = int(raw)
    except ValueError:
        val = 1
    return max(1, val)


class _TailBuffer:
    """Bounded rolling character buffer keeping the most recent N characters."""

    def __init__(self, max_chars: int = TAIL_MAX_CHARS) -> None:
        self.max_chars = max_chars
        self._chunks: deque[str] = deque()
        self._length = 0

    def append(self, text: str) -> None:
        if not text:
            return
        if len(text) >= self.max_chars:
            self._chunks.clear()
            self._chunks.append(text[-self.max_chars :])
            self._length = self.max_chars
            return
        self._chunks.append(text)
        self._length += len(text)
        while self._length > self.max_chars and self._chunks:
            overflow = self._length - self.max_chars
            head = self._chunks[0]
            if len(head) <= overflow:
                self._chunks.popleft()
                self._length -= len(head)
            else:
                self._chunks[0] = head[overflow:]
                self._length -= overflow

    def getvalue(self) -> str:
        return "".join(self._chunks)


class EventBroadcaster:
    """In-memory pub/sub fan-out for Server-Sent Events (SSE) clients."""

    def __init__(self, max_queue_size: int = 256) -> None:
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._max_queue_size = max_queue_size

    @property
    def subscriber_count(self) -> int:
        return len(self._subscribers)

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=self._max_queue_size)
        self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        self._subscribers.discard(q)

    def publish(self, event: str, data: dict[str, Any]) -> None:
        message = {"event": event, "data": data, "ts": utc_now_iso()}
        for q in list(self._subscribers):
            if q.full():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                q.put_nowait(message)
            except asyncio.QueueFull:
                pass


def _parse_progress_line(line: str) -> tuple[float, str, dict[str, Any]] | None:
    stripped = line.strip()
    if not stripped.startswith(PROGRESS_PREFIX):
        return None
    raw_json = stripped[len(PROGRESS_PREFIX) :].strip()
    try:
        payload = json.loads(raw_json)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None

    pct_val = payload.get("pct")
    current = payload.get("current")
    total = payload.get("total")
    if pct_val is None and current is not None and total:
        try:
            pct_val = 100.0 * float(current) / float(total)
        except (TypeError, ValueError, ZeroDivisionError):
            pct_val = 0.0
    try:
        pct = float(pct_val) if pct_val is not None else 0.0
    except (TypeError, ValueError):
        pct = 0.0
    pct = max(0.0, min(100.0, pct))

    msg = payload.get("msg")
    if msg is None:
        if current is not None and total is not None:
            msg = f"{current}/{total} ({pct:.1f}%)"
        else:
            msg = f"{pct:.1f}%"
    return pct, str(msg), payload


def _parse_result_line(line: str) -> dict[str, Any] | None:
    stripped = line.strip()
    if not stripped.startswith(RESULT_PREFIX):
        return None
    raw_json = stripped[len(RESULT_PREFIX) :].strip()
    try:
        payload = json.loads(raw_json)
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


async def _terminate_process_group(proc: asyncio.subprocess.Process, grace_seconds: float = 1.5) -> None:
    if proc.returncode is not None:
        return
    try:
        if os.name == "posix" and proc.pid:
            os.killpg(proc.pid, signal.SIGTERM)
        else:
            proc.terminate()
    except ProcessLookupError:
        return
    except PermissionError:
        try:
            proc.terminate()
        except ProcessLookupError:
            return

    try:
        await asyncio.wait_for(proc.wait(), timeout=grace_seconds)
        return
    except asyncio.TimeoutError:
        pass

    if proc.returncode is not None:
        return
    try:
        if os.name == "posix" and proc.pid:
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
    except ProcessLookupError:
        return
    except PermissionError:
        try:
            proc.kill()
        except ProcessLookupError:
            return
    try:
        await asyncio.wait_for(proc.wait(), timeout=1.5)
    except asyncio.TimeoutError:
        pass


class JobRunner:
    """Asyncio background worker pool executing queued jobs cleanly without CPU contention."""

    def __init__(
        self,
        db: JobDatabase,
        broadcaster: EventBroadcaster,
        concurrency: int | None = None,
        poll_interval: float = 0.25,
        recovery_mode: str = "requeue",
    ) -> None:
        self.db = db
        self.broadcaster = broadcaster
        self.concurrency = max(1, concurrency if concurrency is not None else get_default_concurrency())
        self.poll_interval = poll_interval
        self.recovery_mode = recovery_mode

        self._stop_event: asyncio.Event | None = None
        self._wake_event: asyncio.Event | None = None
        self._workers: list[asyncio.Task[None]] = []
        self._active_procs: dict[int, asyncio.subprocess.Process] = {}
        self._live_tails: dict[int, tuple[_TailBuffer, _TailBuffer]] = {}
        self._cancelled_ids: set[int] = set()
        self._job_done_events: dict[int, asyncio.Event] = {}
        self._recovered_count: int = 0
        self._running: bool = False

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def active_job_ids(self) -> list[int]:
        return sorted(self._active_procs.keys())

    @property
    def recovered_on_startup(self) -> int:
        return self._recovered_count

    def get_live_tails(self, job_id: int) -> tuple[str, str] | None:
        pair = self._live_tails.get(job_id)
        if pair is None:
            return None
        return pair[0].getvalue(), pair[1].getvalue()

    async def start(self) -> None:
        if self._running:
            return
        self._recovered_count = self.db.recover_stale_running_jobs(mode=self.recovery_mode)
        self._stop_event = asyncio.Event()
        self._wake_event = asyncio.Event()
        self._running = True
        self._workers = [
            asyncio.create_task(self._worker_loop(idx), name=f"job-worker-{idx}")
            for idx in range(self.concurrency)
        ]
        self.notify()

    async def stop(self) -> None:
        if not self._running:
            return
        self._running = False
        if self._stop_event is not None:
            self._stop_event.set()
        self.notify()

        # Terminate any active child processes cleanly.
        active = list(self._active_procs.items())
        for job_id, proc in active:
            self._cancelled_ids.add(job_id)
            await _terminate_process_group(proc, grace_seconds=1.0)

        for task in self._workers:
            task.cancel()
        if self._workers:
            await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()
        self._active_procs.clear()
        self._live_tails.clear()
        self._cancelled_ids.clear()
        self._job_done_events.clear()

    def notify(self) -> None:
        if self._wake_event is not None:
            self._wake_event.set()

    async def cancel_job(self, job_id: int) -> tuple[dict[str, Any] | None, str]:
        job, state = self.db.cancel_job(job_id)
        if state == "not_found":
            return None, "not_found"
        if state == "cancelled_queued":
            if job is not None:
                self.broadcaster.publish("job_cancelled", {"job": job, "counts": self.db.get_counts()})
            return job, "cancelled"
        if state == "already_terminal":
            return job, "already_terminal"

        # state == "cancelling_running"
        self._cancelled_ids.add(job_id)
        proc = self._active_procs.get(job_id)
        done_evt = self._job_done_events.get(job_id)
        if proc is not None:
            await _terminate_process_group(proc, grace_seconds=1.5)
        if done_evt is not None:
            try:
                await asyncio.wait_for(done_evt.wait(), timeout=3.0)
            except asyncio.TimeoutError:
                pass
        updated = self.db.get_job(job_id)
        if updated is not None and updated["status"] != "cancelled":
            # Edge case: job was marked running in DB without a live proc handle.
            updated = self.db.complete_job(
                job_id,
                status="cancelled",
                exit_code=-15,
                elapsed_seconds=0.0,
                stdout_tail=updated.get("stdout_tail", ""),
                stderr_tail=updated.get("stderr_tail", ""),
                progress_detail="Cancelled by user",
            )
            if updated is not None:
                self.broadcaster.publish("job_cancelled", {"job": updated, "counts": self.db.get_counts()})
        return updated, "cancelled"

    async def cancel_all_running(self) -> None:
        for job_id in list(self._active_procs.keys()):
            await self.cancel_job(job_id)

    async def _worker_loop(self, worker_idx: int) -> None:
        assert self._stop_event is not None
        assert self._wake_event is not None
        try:
            while not self._stop_event.is_set():
                job = self.db.claim_next_queued_job()
                if job is None:
                    self._wake_event.clear()
                    # Re-check once after clearing to avoid missed wakeups.
                    job = self.db.claim_next_queued_job()
                    if job is None:
                        try:
                            await asyncio.wait_for(self._wake_event.wait(), timeout=self.poll_interval)
                        except asyncio.TimeoutError:
                            pass
                        continue
                await self._execute_job(job)
        except asyncio.CancelledError:
            raise

    async def _execute_job(self, job: dict[str, Any]) -> None:
        job_id = int(job["id"])
        cmd = job.get("command") or []
        workdir = job.get("workdir") or str(PROJECT_ROOT)
        extra_env = job.get("env") or {}

        merged_env = os.environ.copy()
        merged_env.setdefault("PYTHONUNBUFFERED", "1")
        for k, v in extra_env.items():
            merged_env[str(k)] = str(v)

        stdout_buf = _TailBuffer(TAIL_MAX_CHARS)
        stderr_buf = _TailBuffer(TAIL_MAX_CHARS)
        self._live_tails[job_id] = (stdout_buf, stderr_buf)
        done_evt = asyncio.Event()
        self._job_done_events[job_id] = done_evt

        self.broadcaster.publish("job_started", {"job": job, "counts": self.db.get_counts()})

        t0 = time.monotonic()
        result_metrics: dict[str, Any] | None = None
        proc: asyncio.subprocess.Process | None = None

        try:
            if not cmd:
                raise ValueError("Job command is empty")

            proc = await asyncio.create_subprocess_exec(
                *[str(tok) for tok in cmd],
                cwd=workdir,
                env=merged_env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                limit=STREAM_READ_LIMIT,
                start_new_session=(os.name == "posix"),
            )
            self._active_procs[job_id] = proc

            # Handle cancellation that raced during process startup.
            if job_id in self._cancelled_ids:
                await _terminate_process_group(proc, grace_seconds=1.0)

            async def _read_stdout() -> None:
                nonlocal result_metrics
                assert proc is not None and proc.stdout is not None
                stream = proc.stdout
                while True:
                    try:
                        raw = await stream.readline()
                    except ValueError:
                        raw = await stream.read(65536)
                    if not raw:
                        break
                    line = raw.decode("utf-8", errors="replace")
                    stdout_buf.append(line)

                    prog = _parse_progress_line(line)
                    if prog is not None:
                        pct, msg, payload = prog
                        updated = self.db.update_progress(job_id, pct, msg)
                        self.broadcaster.publish(
                            "job_progress",
                            {
                                "job_id": job_id,
                                "progress": pct,
                                "progress_detail": msg,
                                "payload": payload,
                                "job": updated,
                            },
                        )
                        continue

                    res = _parse_result_line(line)
                    if res is not None:
                        result_metrics = res
                        self.broadcaster.publish(
                            "job_result",
                            {"job_id": job_id, "metrics": res},
                        )

            async def _read_stderr() -> None:
                assert proc is not None and proc.stderr is not None
                stream = proc.stderr
                while True:
                    try:
                        raw = await stream.readline()
                    except ValueError:
                        raw = await stream.read(65536)
                    if not raw:
                        break
                    stderr_buf.append(raw.decode("utf-8", errors="replace"))

            await asyncio.gather(_read_stdout(), _read_stderr())
            returncode = await proc.wait()
            elapsed = time.monotonic() - t0

            if job_id in self._cancelled_ids:
                final_status = "cancelled"
                detail = "Cancelled by user"
                final_progress = None
            elif returncode == 0:
                final_status = "completed"
                final_progress = 100.0
                if isinstance(result_metrics, dict) and result_metrics.get("median_seconds") is not None:
                    detail = f"Completed (median {float(result_metrics['median_seconds']):.4f}s)"
                else:
                    detail = f"Completed in {elapsed:.3f}s"
            else:
                final_status = "failed"
                final_progress = None
                detail = f"Exited with code {returncode}"

            updated_job = self.db.complete_job(
                job_id,
                status=final_status,
                exit_code=returncode,
                elapsed_seconds=elapsed,
                stdout_tail=stdout_buf.getvalue(),
                stderr_tail=stderr_buf.getvalue(),
                result_metrics=result_metrics,
                progress=final_progress,
                progress_detail=detail,
            )
            if updated_job is not None:
                self.broadcaster.publish(
                    f"job_{final_status}",
                    {"job": updated_job, "counts": self.db.get_counts()},
                )
        except asyncio.CancelledError:
            if proc is not None and proc.returncode is None:
                await _terminate_process_group(proc, grace_seconds=0.5)
            raise
        except Exception as exc:
            elapsed = time.monotonic() - t0
            stderr_buf.append(f"\n[job_server error] {type(exc).__name__}: {exc}\n")
            updated_job = self.db.complete_job(
                job_id,
                status="failed",
                exit_code=-1,
                elapsed_seconds=elapsed,
                stdout_tail=stdout_buf.getvalue(),
                stderr_tail=stderr_buf.getvalue(),
                result_metrics=result_metrics,
                progress_detail=f"Launch failed: {type(exc).__name__}: {exc}",
            )
            if updated_job is not None:
                self.broadcaster.publish(
                    "job_failed",
                    {"job": updated_job, "counts": self.db.get_counts()},
                )
        finally:
            self._active_procs.pop(job_id, None)
            self._live_tails.pop(job_id, None)
            self._cancelled_ids.discard(job_id)
            done_evt.set()
            self._job_done_events.pop(job_id, None)
