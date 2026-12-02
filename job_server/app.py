"""FastAPI REST + SSE application for the CFD benchmark job server."""

from __future__ import annotations

import asyncio
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator

from job_server.db import PROJECT_ROOT, JobDatabase, utc_now_iso
from job_server.runner import EventBroadcaster, JobRunner

STATIC_DIR = Path(__file__).resolve().parent / "static"


class JobCreate(BaseModel):
    label: str = Field(..., min_length=1, description="Human-readable config label")
    command: list[str] = Field(..., min_length=1, description="Executable argv token list")
    suite: str = Field(default="default", min_length=1)
    language: str = Field(default="python", min_length=1)
    phase: str = Field(default="standard", min_length=1)
    flags: dict[str, Any] = Field(default_factory=dict)
    env: dict[str, str] = Field(default_factory=dict)
    workdir: str | None = Field(default=None)

    @field_validator("label", "suite", "language", "phase")
    @classmethod
    def _strip_non_empty(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("must not be empty")
        return s

    @field_validator("command")
    @classmethod
    def _validate_command(cls, v: list[str]) -> list[str]:
        tokens = [str(tok) for tok in v]
        if not tokens or not tokens[0].strip():
            raise ValueError("command must contain at least one non-empty executable token")
        return tokens

    def to_db_spec(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "command": self.command,
            "suite": self.suite,
            "language": self.language.lower(),
            "phase": self.phase.lower(),
            "flags": self.flags,
            "env": self.env,
            "workdir": self.workdir or str(PROJECT_ROOT),
        }


class JobBatchCreate(BaseModel):
    jobs: list[JobCreate] = Field(default_factory=list)


def _format_sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def create_app(
    db_path: str | Path | None = None,
    concurrency: int | None = None,
    heartbeat_seconds: float = 15.0,
) -> FastAPI:
    """Create a configured FastAPI application with managed DB and worker lifecycle."""

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        db = JobDatabase(db_path=db_path)
        broadcaster = EventBroadcaster()
        runner = JobRunner(db=db, broadcaster=broadcaster, concurrency=concurrency)
        app_instance.state.db = db
        app_instance.state.broadcaster = broadcaster
        app_instance.state.runner = runner
        await runner.start()
        try:
            yield
        finally:
            await runner.stop()
            db.close()

    app_instance = FastAPI(
        title="CFD Optimization Benchmark Job Server",
        version="1.0.0",
        lifespan=lifespan,
    )

    def _get_state(request: Request) -> tuple[JobDatabase, JobRunner, EventBroadcaster]:
        return request.app.state.db, request.app.state.runner, request.app.state.broadcaster

    @app_instance.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Dashboard static/index.html not found")
        return FileResponse(index_path, media_type="text/html; charset=utf-8")

    @app_instance.get("/api/health")
    async def health(request: Request) -> dict[str, Any]:
        db, runner, broadcaster = _get_state(request)
        return {
            "status": "ok",
            "worker_running": runner.is_running,
            "concurrency": runner.concurrency,
            "active_job_ids": runner.active_job_ids,
            "recovered_on_startup": runner.recovered_on_startup,
            "sse_clients": broadcaster.subscriber_count,
            "db_path": str(db.db_path),
            "counts": db.get_counts(),
        }

    @app_instance.get("/api/jobs")
    async def list_jobs(
        request: Request,
        suite: str | None = Query(default=None),
        language: str | None = Query(default=None),
        phase: str | None = Query(default=None),
        status: str | None = Query(default=None),
        search: str | None = Query(default=None),
        limit: int | None = Query(default=None, ge=1),
        include_logs: bool = Query(default=True),
    ) -> dict[str, Any]:
        db, runner, _ = _get_state(request)
        jobs = db.list_jobs(
            suite=suite,
            language=language,
            phase=phase,
            status=status,
            search=search,
            limit=limit,
            include_logs=include_logs,
        )
        if include_logs:
            for j in jobs:
                if j["status"] == "running":
                    tails = runner.get_live_tails(int(j["id"]))
                    if tails is not None:
                        j["stdout_tail"], j["stderr_tail"] = tails
        return {
            "jobs": jobs,
            "count": len(jobs),
            "counts": db.get_counts(),
        }

    @app_instance.get("/api/jobs/{job_id}")
    async def get_job(job_id: int, request: Request) -> dict[str, Any]:
        db, runner, _ = _get_state(request)
        job = db.get_job(job_id, include_logs=True)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
        if job["status"] == "running":
            tails = runner.get_live_tails(job_id)
            if tails is not None:
                job["stdout_tail"], job["stderr_tail"] = tails
        return job

    @app_instance.post("/api/jobs", status_code=201)
    async def enqueue_job(payload: JobCreate, request: Request) -> dict[str, Any]:
        db, runner, broadcaster = _get_state(request)
        job = db.enqueue_job(payload.to_db_spec())
        broadcaster.publish("job_enqueued", {"job": job, "counts": db.get_counts()})
        runner.notify()
        return job

    @app_instance.post("/api/jobs/batch", status_code=201)
    async def enqueue_batch(
        payload: JobBatchCreate | list[JobCreate],
        request: Request,
    ) -> dict[str, Any]:
        db, runner, broadcaster = _get_state(request)
        items = payload.jobs if isinstance(payload, JobBatchCreate) else payload
        specs = [item.to_db_spec() for item in items]
        created = db.enqueue_batch(specs)
        if created:
            broadcaster.publish(
                "job_enqueued",
                {
                    "count": len(created),
                    "job_ids": [j["id"] for j in created],
                    "jobs": created,
                    "counts": db.get_counts(),
                },
            )
            runner.notify()
        return {
            "count": len(created),
            "job_ids": [j["id"] for j in created],
            "jobs": created,
        }

    @app_instance.post("/api/jobs/{job_id}/cancel")
    async def cancel_job(job_id: int, request: Request) -> dict[str, Any]:
        _, runner, _ = _get_state(request)
        job, state = await runner.cancel_job(job_id)
        if state == "not_found" or job is None:
            raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
        return job

    @app_instance.post("/api/jobs/{job_id}/retry")
    async def retry_job(job_id: int, request: Request) -> dict[str, Any]:
        db, runner, broadcaster = _get_state(request)
        job, state = db.retry_job(job_id)
        if state == "not_found" or job is None:
            raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
        if state == "invalid_state":
            raise HTTPException(
                status_code=409,
                detail=f"Job {job_id} has status '{job['status']}' and cannot be retried (only failed or cancelled jobs can be retried)",
            )
        broadcaster.publish("job_retried", {"job": job, "counts": db.get_counts()})
        runner.notify()
        return job

    @app_instance.delete("/api/jobs")
    async def clear_jobs(
        request: Request,
        confirm: bool = Query(default=False),
        suite: str | None = Query(default=None),
    ) -> dict[str, Any]:
        if not confirm:
            raise HTTPException(
                status_code=400,
                detail="Confirmation required: pass ?confirm=true to clear jobs",
            )
        db, runner, broadcaster = _get_state(request)
        if suite is None:
            await runner.cancel_all_running()
        else:
            for active_id in list(runner.active_job_ids):
                active_job = db.get_job(active_id, include_logs=False)
                if active_job and active_job.get("suite") == suite:
                    await runner.cancel_job(active_id)
        deleted = db.clear_jobs(suite=suite)
        counts = db.get_counts()
        broadcaster.publish("queue_cleared", {"deleted": deleted, "suite": suite, "counts": counts})
        return {"deleted": deleted, "suite": suite, "counts": counts}

    @app_instance.get("/api/summary")
    async def summary(request: Request) -> dict[str, Any]:
        db, _, _ = _get_state(request)
        return db.get_summary()

    @app_instance.get("/api/events")
    async def events(request: Request) -> StreamingResponse:
        db, runner, broadcaster = _get_state(request)
        queue = broadcaster.subscribe()

        async def event_stream() -> AsyncIterator[str]:
            try:
                yield _format_sse(
                    "connected",
                    {
                        "ts": utc_now_iso(),
                        "worker_running": runner.is_running,
                        "counts": db.get_counts(),
                    },
                )
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        msg = await asyncio.wait_for(queue.get(), timeout=heartbeat_seconds)
                        yield _format_sse(msg["event"], msg["data"])
                    except asyncio.TimeoutError:
                        yield _format_sse(
                            "heartbeat",
                            {
                                "ts": utc_now_iso(),
                                "worker_running": runner.is_running,
                                "active_job_ids": runner.active_job_ids,
                                "counts": db.get_counts(),
                            },
                        )
            except asyncio.CancelledError:
                return
            finally:
                broadcaster.unsubscribe(queue)

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return app_instance


app = create_app()


if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("JOB_SERVER_HOST", "127.0.0.1")
    port = int(os.environ.get("JOB_SERVER_PORT", "8765"))
    uvicorn.run("job_server.app:app", host=host, port=port, log_level="info")
