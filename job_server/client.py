"""Lightweight httpx client helper for interacting with the CFD job server."""

from __future__ import annotations

import time
from typing import Any, Callable

import httpx

from job_server.db import TERMINAL_STATUSES


class JobServerClient:
    """Synchronous HTTP client for submitting and tracking jobs on the job server."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8765",
        timeout: float = 30.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._owns_client = client is None
        self._client = client if client is not None else httpx.Client(base_url=self.base_url, timeout=timeout)

    def __enter__(self) -> "JobServerClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _url(self, path: str) -> str:
        if self._owns_client:
            return path
        if getattr(self._client, "base_url", None):
            return path
        return f"{self.base_url}{path}"

    def health(self) -> dict[str, Any]:
        resp = self._client.get(self._url("/api/health"))
        resp.raise_for_status()
        return resp.json()

    def submit_job(self, job: dict[str, Any]) -> dict[str, Any]:
        resp = self._client.post(self._url("/api/jobs"), json=job)
        resp.raise_for_status()
        return resp.json()

    def submit_batch(self, jobs: list[dict[str, Any]]) -> dict[str, Any]:
        resp = self._client.post(self._url("/api/jobs/batch"), json={"jobs": jobs})
        resp.raise_for_status()
        return resp.json()

    def get_job(self, job_id: int) -> dict[str, Any]:
        resp = self._client.get(self._url(f"/api/jobs/{job_id}"))
        resp.raise_for_status()
        return resp.json()

    def list_jobs(
        self,
        *,
        suite: str | None = None,
        language: str | None = None,
        phase: str | None = None,
        status: str | None = None,
        search: str | None = None,
        include_logs: bool = True,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"include_logs": str(include_logs).lower()}
        if suite is not None:
            params["suite"] = suite
        if language is not None:
            params["language"] = language
        if phase is not None:
            params["phase"] = phase
        if status is not None:
            params["status"] = status
        if search is not None:
            params["search"] = search

        resp = self._client.get(self._url("/api/jobs"), params=params)
        resp.raise_for_status()
        data = resp.json()
        if isinstance(data, list):
            return data
        return list(data.get("jobs", []))

    def cancel_job(self, job_id: int) -> dict[str, Any]:
        resp = self._client.post(self._url(f"/api/jobs/{job_id}/cancel"))
        resp.raise_for_status()
        return resp.json()

    def retry_job(self, job_id: int) -> dict[str, Any]:
        resp = self._client.post(self._url(f"/api/jobs/{job_id}/retry"))
        resp.raise_for_status()
        return resp.json()

    def clear_jobs(self, *, confirm: bool = True, suite: str | None = None) -> dict[str, Any]:
        params: dict[str, Any] = {"confirm": str(confirm).lower()}
        if suite is not None:
            params["suite"] = suite
        resp = self._client.delete(self._url("/api/jobs"), params=params)
        resp.raise_for_status()
        return resp.json()

    def summary(self) -> dict[str, Any]:
        resp = self._client.get(self._url("/api/summary"))
        resp.raise_for_status()
        return resp.json()

    def wait_for_job(
        self,
        job_id: int,
        poll_interval: float = 0.25,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        deadline = (time.monotonic() + timeout) if timeout is not None else None
        while True:
            job = self.get_job(job_id)
            if job.get("status") in TERMINAL_STATUSES:
                return job
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for job {job_id} (status={job.get('status')})")
            time.sleep(poll_interval)

    def wait_for_suite(
        self,
        suite: str,
        poll_interval: float = 0.5,
        timeout: float | None = None,
        on_update: Callable[[list[dict[str, Any]]], None] | None = None,
    ) -> list[dict[str, Any]]:
        """Poll until every job in `suite` reaches a terminal status."""
        deadline = (time.monotonic() + timeout) if timeout is not None else None
        last_sig: tuple[tuple[int, str, float, str], ...] | None = None
        while True:
            jobs = self.list_jobs(suite=suite)
            sig = tuple(
                (int(j["id"]), str(j["status"]), float(j.get("progress") or 0.0), str(j.get("progress_detail") or ""))
                for j in jobs
            )
            if on_update is not None and sig != last_sig:
                on_update(jobs)
                last_sig = sig

            if jobs and all(j.get("status") in TERMINAL_STATUSES for j in jobs):
                return jobs
            if not jobs:
                return jobs
            if deadline is not None and time.monotonic() >= deadline:
                pending = [j["label"] for j in jobs if j.get("status") not in TERMINAL_STATUSES]
                raise TimeoutError(
                    f"Timed out waiting for suite '{suite}'; still pending ({len(pending)}): {pending[:5]}"
                )
            time.sleep(poll_interval)
