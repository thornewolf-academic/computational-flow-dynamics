"""Comprehensive test suite for the FastAPI + SQLite + TailwindCSS job server."""

from __future__ import annotations

import json
import socket
import sqlite3
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient

from job_server.app import create_app
from job_server.client import JobServerClient
from job_server.db import JobDatabase


def _wait_until(predicate, timeout: float = 15.0, interval: float = 0.05):
    deadline = time.monotonic() + timeout
    last_val = None
    while time.monotonic() < deadline:
        last_val = predicate()
        if last_val:
            return last_val
        time.sleep(interval)
    raise AssertionError(f"Condition not met within {timeout}s (last={last_val!r})")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_dashboard_health_and_wal_mode(tmp_path: Path) -> None:
    db_path = tmp_path / "jobs.db"
    app = create_app(db_path=db_path, concurrency=1)
    with TestClient(app) as client:
        # Dashboard HTML served with TailwindCSS
        resp = client.get("/")
        assert resp.status_code == 200
        assert "text/html" in resp.headers["content-type"]
        assert "https://cdn.tailwindcss.com" in resp.text
        assert "/api/events" in resp.text
        assert "Overall Queue Progress" in resp.text

        # Health endpoint
        health = client.get("/api/health").json()
        assert health["status"] == "ok"
        assert health["worker_running"] is True
        assert health["concurrency"] == 1
        assert health["db_path"] == str(db_path)
        assert health["counts"]["total"] == 0

        # Confirm SQLite WAL mode is enabled
        conn = sqlite3.connect(str(db_path))
        try:
            mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            assert str(mode).lower() == "wal"
        finally:
            conn.close()


def test_binary_command_live_progress_and_result_parsing(tmp_path: Path) -> None:
    db_path = tmp_path / "jobs_progress.db"
    app = create_app(db_path=db_path, concurrency=1)

    script = (
        'echo \'@@PROGRESS {"pct": 30.0, "current": 1, "total": 3, "msg": "repeat 1/3 (0.050s)"}\'; '
        "sleep 0.35; "
        'echo \'@@PROGRESS {"pct": 70.0, "current": 2, "total": 3, "msg": "repeat 2/3 (0.048s)"}\'; '
        "echo 'stderr diagnostic line' >&2; "
        "sleep 0.15; "
        'echo \'@@RESULT {"median_seconds": 0.048, "min_seconds": 0.045, "seconds_per_step": 0.0024, '
        '"psi_iterations_total": 1240, "max_err_vs_jacobi_ref": 1.25e-7, '
        '"max_err_vs_exact_ref": 3.4e-5, "final_poisson_residual": 8.9e-7, "extra_tag": "ok"}\''
    )

    with TestClient(app) as client:
        create_resp = client.post(
            "/api/jobs",
            json={
                "suite": "fortran-std",
                "language": "fortran",
                "phase": "standard",
                "label": "F_std_11111",
                "flags": {"O3": 1, "simd": 1, "omp": 1},
                "command": ["/bin/sh", "-c", script],
            },
        )
        assert create_resp.status_code == 201
        job_id = create_resp.json()["id"]

        # Observe intermediate live progress while running
        saw_live_progress = False
        deadline = time.monotonic() + 10.0
        final_job = None
        while time.monotonic() < deadline:
            j = client.get(f"/api/jobs/{job_id}").json()
            if j["status"] == "running" and j["progress"] >= 30.0 and "repeat" in j["progress_detail"]:
                saw_live_progress = True
            if j["status"] == "completed":
                final_job = j
                break
            time.sleep(0.05)

        assert final_job is not None, "Job did not complete in time"
        assert saw_live_progress, "Expected to observe live @@PROGRESS updates during execution"
        assert final_job["exit_code"] == 0
        assert final_job["progress"] == pytest.approx(100.0)
        assert final_job["elapsed_seconds"] > 0.3
        assert final_job["median_seconds"] == pytest.approx(0.048)
        assert final_job["min_seconds"] == pytest.approx(0.045)
        assert final_job["seconds_per_step"] == pytest.approx(0.0024)
        assert final_job["psi_iterations_total"] == 1240
        assert final_job["max_err_vs_jacobi_ref"] == pytest.approx(1.25e-7)
        assert final_job["max_err_vs_exact_ref"] == pytest.approx(3.4e-5)
        assert final_job["final_poisson_residual"] == pytest.approx(8.9e-7)
        assert final_job["metrics"]["extra_tag"] == "ok"
        assert json.loads(final_job["metrics_json"])["extra_tag"] == "ok"
        assert "@@RESULT" in final_job["stdout_tail"]
        assert "stderr diagnostic line" in final_job["stderr_tail"]


def test_uv_run_command_with_env_vars(tmp_path: Path) -> None:
    db_path = tmp_path / "jobs_uv.db"
    app = create_app(db_path=db_path, concurrency=1)

    py_snippet = (
        "import json, os; "
        "assert os.environ.get('CFD_TEST_TOKEN') == 'uv-env-42'; "
        "print('@@PROGRESS ' + json.dumps({'pct': 50.0, 'current': 1, 'total': 2, 'msg': 'uv step 1/2'}), flush=True); "
        "print('@@RESULT ' + json.dumps({'median_seconds': 0.112, 'min_seconds': 0.109, "
        "'seconds_per_step': 0.0056, 'psi_iterations_total': 20, "
        "'max_err_vs_jacobi_ref': 4.1e-5, 'max_err_vs_exact_ref': 2.2e-14, "
        "'final_poisson_residual': 1.1e-13}), flush=True)"
    )

    with TestClient(app) as client:
        resp = client.post(
            "/api/jobs",
            json={
                "suite": "python-num",
                "language": "python",
                "phase": "numerical",
                "label": "P_num_dst2d_e0_m1_f1",
                "flags": {"solver": "dst2d", "e": 0, "m": 1, "f": 1},
                "command": ["uv", "run", "--no-sync", "python", "-c", py_snippet],
                "env": {"CFD_TEST_TOKEN": "uv-env-42"},
            },
        )
        assert resp.status_code == 201
        job_id = resp.json()["id"]

        done = _wait_until(
            lambda: (j := client.get(f"/api/jobs/{job_id}").json()) if client.get(f"/api/jobs/{job_id}").json()["status"] in ("completed", "failed") else None,
            timeout=20.0,
        )
        assert done["status"] == "completed", f"uv job failed: stderr={done['stderr_tail']}"
        assert done["exit_code"] == 0
        assert done["median_seconds"] == pytest.approx(0.112)
        assert done["psi_iterations_total"] == 20
        assert done["max_err_vs_exact_ref"] == pytest.approx(2.2e-14)


def test_batch_submission_filtering_and_summary_speedups(tmp_path: Path) -> None:
    db_path = tmp_path / "jobs_batch.db"
    app = create_app(db_path=db_path, concurrency=1)

    def _echo_result_cmd(median_s: float, iters: int = 100) -> list[str]:
        payload = json.dumps(
            {
                "median_seconds": median_s,
                "min_seconds": median_s * 0.95,
                "seconds_per_step": median_s / 20.0,
                "psi_iterations_total": iters,
                "max_err_vs_jacobi_ref": 1.0e-7,
                "max_err_vs_exact_ref": 2.0e-5,
            }
        )
        return [sys.executable, "-c", f"print('@@RESULT ' + {payload!r}, flush=True)"]

    batch = [
        {
            "suite": "reference",
            "language": "fortran",
            "phase": "reference",
            "label": "F_ref",
            "flags": {"baseline": True},
            "command": _echo_result_cmd(2.0, 500),
        },
        {
            "suite": "fortran-std",
            "language": "fortran",
            "phase": "standard",
            "label": "F_std_00000",
            "flags": {"f1": 0, "f2": 0},
            "command": _echo_result_cmd(1.0, 500),
        },
        {
            "suite": "fortran-std",
            "language": "fortran",
            "phase": "standard",
            "label": "F_std_11111",
            "flags": {"f1": 1, "f2": 1},
            "command": _echo_result_cmd(0.25, 500),
        },
        {
            "suite": "python-std",
            "language": "python",
            "phase": "standard",
            "label": "P_std_0000",
            "flags": {"jit": 0},
            "command": _echo_result_cmd(4.0, 500),
        },
        {
            "suite": "python-num",
            "language": "python",
            "phase": "numerical",
            "label": "P_num_dst2d_e0_m1_f1",
            "flags": {"solver": "dst2d", "m": 1, "f": 1},
            "command": _echo_result_cmd(0.1, 20),
        },
    ]

    with TestClient(app) as client:
        res = client.post("/api/jobs/batch", json={"jobs": batch})
        assert res.status_code == 201
        body = res.json()
        assert body["count"] == 5
        assert len(body["job_ids"]) == 5

        # Wait for all 5 jobs to finish
        _wait_until(lambda: client.get("/api/health").json()["counts"]["completed"] == 5, timeout=15.0)

        # Filtering checks
        f_jobs = client.get("/api/jobs", params={"language": "fortran"}).json()["jobs"]
        assert len(f_jobs) == 3
        p_num = client.get("/api/jobs", params={"language": "python", "phase": "numerical"}).json()["jobs"]
        assert len(p_num) == 1
        assert p_num[0]["label"] == "P_num_dst2d_e0_m1_f1"
        suite_jobs = client.get("/api/jobs", params={"suite": "fortran-std", "status": "completed"}).json()["jobs"]
        assert len(suite_jobs) == 2

        # Summary speedup calculations
        summary = client.get("/api/summary").json()
        assert summary["counts"]["completed"] == 5
        assert summary["overall_progress"] == pytest.approx(100.0)
        assert summary["language_baselines"]["fortran"]["label"] == "F_ref"
        assert summary["language_baselines"]["python"]["label"] == "P_std_0000"

        groups = {(g["language"], g["phase"]): g for g in summary["groups"]}
        f_std = groups[("fortran", "standard")]
        assert f_std["baseline_label"] == "F_std_00000"
        assert f_std["best_label"] == "F_std_11111"
        assert f_std["best_speedup_vs_phase_baseline"] == pytest.approx(4.0)
        assert f_std["best_speedup_vs_language_baseline"] == pytest.approx(8.0)

        p_num_grp = groups[("python", "numerical")]
        assert p_num_grp["best_label"] == "P_num_dst2d_e0_m1_f1"
        assert p_num_grp["best_speedup_vs_language_baseline"] == pytest.approx(40.0)

        assert summary["best_by_language"]["fortran"]["label"] == "F_std_11111"
        assert summary["best_by_language"]["fortran"]["speedup_vs_language_baseline"] == pytest.approx(8.0)
        assert summary["best_by_language"]["python"]["label"] == "P_num_dst2d_e0_m1_f1"
        assert summary["best_by_language"]["python"]["speedup_vs_language_baseline"] == pytest.approx(40.0)


def test_cancel_queued_and_running_retry_and_clear(tmp_path: Path) -> None:
    db_path = tmp_path / "jobs_cancel.db"
    app = create_app(db_path=db_path, concurrency=1)

    with TestClient(app) as client:
        # Enqueue two slow jobs under concurrency=1
        batch = client.post(
            "/api/jobs/batch",
            json=[
                {
                    "suite": "cancel-suite",
                    "language": "python",
                    "phase": "standard",
                    "label": "slow_1",
                    "command": ["/bin/sh", "-c", "sleep 30"],
                },
                {
                    "suite": "cancel-suite",
                    "language": "python",
                    "phase": "standard",
                    "label": "slow_2",
                    "command": ["/bin/sh", "-c", "sleep 30"],
                },
            ],
        ).json()
        id1, id2 = batch["job_ids"]

        # Wait for job 1 to start running while job 2 remains queued
        _wait_until(lambda: client.get(f"/api/jobs/{id1}").json()["status"] == "running", timeout=5.0)
        assert client.get(f"/api/jobs/{id2}").json()["status"] == "queued"

        # Cancel queued job #2 first
        c2 = client.post(f"/api/jobs/{id2}/cancel")
        assert c2.status_code == 200
        assert c2.json()["status"] == "cancelled"

        # Cancel running job #1
        t0 = time.monotonic()
        c1 = client.post(f"/api/jobs/{id1}/cancel")
        elapsed_cancel = time.monotonic() - t0
        assert c1.status_code == 200
        assert c1.json()["status"] == "cancelled"
        assert elapsed_cancel < 5.0

        # Failing job + retry flow
        fail_job = client.post(
            "/api/jobs",
            json={
                "suite": "retry-suite",
                "language": "python",
                "phase": "standard",
                "label": "flaky_fail",
                "command": ["/bin/sh", "-c", "echo 'boom' >&2; exit 3"],
            },
        ).json()
        fid = fail_job["id"]
        _wait_until(lambda: client.get(f"/api/jobs/{fid}").json()["status"] == "failed", timeout=5.0)
        assert client.get(f"/api/jobs/{fid}").json()["exit_code"] == 3

        retry_resp = client.post(f"/api/jobs/{fid}/retry")
        assert retry_resp.status_code == 200
        assert retry_resp.json()["status"] == "queued"
        _wait_until(lambda: client.get(f"/api/jobs/{fid}").json()["status"] == "failed", timeout=5.0)

        # Completed job cannot be retried (409 Conflict)
        ok_job = client.post(
            "/api/jobs",
            json={
                "suite": "retry-suite",
                "language": "python",
                "phase": "standard",
                "label": "quick_ok",
                "command": ["/bin/sh", "-c", "echo ok"],
            },
        ).json()
        _wait_until(lambda: client.get(f"/api/jobs/{ok_job['id']}").json()["status"] == "completed", timeout=5.0)
        assert client.post(f"/api/jobs/{ok_job['id']}/retry").status_code == 409

        # DELETE without confirm=true fails with 400
        assert client.delete("/api/jobs").status_code == 400
        cleared = client.delete("/api/jobs", params={"confirm": "true"})
        assert cleared.status_code == 200
        assert cleared.json()["deleted"] == 4
        assert client.get("/api/health").json()["counts"]["total"] == 0


def test_stale_running_job_recovery_on_startup(tmp_path: Path) -> None:
    db_path = tmp_path / "jobs_recover.db"
    # Seed DB directly with a stale 'running' job (simulating a server crash)
    db = JobDatabase(db_path)
    created = db.enqueue_job(
        {
            "suite": "recovery",
            "language": "python",
            "phase": "standard",
            "label": "stale_job",
            "command": [
                sys.executable,
                "-c",
                "import json; print('@@RESULT ' + json.dumps({'median_seconds': 0.05}), flush=True)",
            ],
        }
    )
    claimed = db.claim_next_queued_job()
    assert claimed is not None and claimed["status"] == "running"
    db.close()

    # Boot app -> should recover stale 'running' job back to 'queued' and execute it
    app = create_app(db_path=db_path, concurrency=1)
    with TestClient(app) as client:
        health = client.get("/api/health").json()
        assert health["recovered_on_startup"] == 1
        done = _wait_until(
            lambda: (j := client.get(f"/api/jobs/{created['id']}").json()) if client.get(f"/api/jobs/{created['id']}").json()["status"] == "completed" else None,
            timeout=10.0,
        )
        assert done["median_seconds"] == pytest.approx(0.05)


def test_client_and_live_sse_stream_over_http(tmp_path: Path) -> None:
    """End-to-end test over real localhost HTTP verifying JobServerClient and live /api/events SSE."""
    db_path = tmp_path / "jobs_http.db"
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    app = create_app(db_path=db_path, concurrency=1, heartbeat_seconds=2.0)

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    try:
        # Wait until live HTTP server responds
        _wait_until(
            lambda: (httpx.get(f"{base_url}/api/health", timeout=1.0).status_code == 200)
            if _try_connect(base_url)
            else False,
            timeout=10.0,
        )

        received_events: list[str] = []
        sse_connected = threading.Event()
        sse_stop = threading.Event()

        def _sse_listener() -> None:
            with httpx.Client(timeout=httpx.Timeout(10.0, read=10.0)) as sse_client:
                with sse_client.stream("GET", f"{base_url}/api/events") as stream:
                    for line in stream.iter_lines():
                        if sse_stop.is_set():
                            break
                        if line.startswith("event: "):
                            ev = line[len("event: ") :].strip()
                            received_events.append(ev)
                            if ev == "connected":
                                sse_connected.set()
                            if ev == "job_completed":
                                break

        sse_thread = threading.Thread(target=_sse_listener, daemon=True)
        sse_thread.start()
        assert sse_connected.wait(timeout=5.0), "SSE stream did not emit initial connected event"

        with JobServerClient(base_url=base_url) as jclient:
            h = jclient.health()
            assert h["status"] == "ok"
            assert h["worker_running"] is True

            py_cmd = (
                "import json, time; "
                "print('@@PROGRESS ' + json.dumps({'pct': 50, 'current': 1, 'total': 2, 'msg': 'half'}), flush=True); "
                "time.sleep(0.1); "
                "print('@@RESULT ' + json.dumps({'median_seconds': 0.09, 'min_seconds': 0.08}), flush=True)"
            )
            batch_resp = jclient.submit_batch(
                [
                    {
                        "suite": "client-e2e",
                        "language": "python",
                        "phase": "standard",
                        "label": "P_client_00",
                        "flags": {"opt": 0},
                        "command": [sys.executable, "-c", py_cmd],
                    },
                    {
                        "suite": "client-e2e",
                        "language": "python",
                        "phase": "standard",
                        "label": "P_client_01",
                        "flags": {"opt": 1},
                        "command": [sys.executable, "-c", py_cmd.replace("0.09", "0.045")],
                    },
                ]
            )
            assert batch_resp["count"] == 2

            results = jclient.wait_for_suite("client-e2e", poll_interval=0.1, timeout=15.0)
            assert len(results) == 2
            assert all(r["status"] == "completed" for r in results)

            listed = jclient.list_jobs(suite="client-e2e", status="completed")
            assert len(listed) == 2

            summary = jclient.summary()
            assert summary["best_by_language"]["python"]["label"] == "P_client_01"
            assert summary["best_by_language"]["python"]["speedup_vs_language_baseline"] == pytest.approx(2.0)

        sse_thread.join(timeout=5.0)
        sse_stop.set()
        assert "connected" in received_events
        assert "job_progress" in received_events
        assert "job_completed" in received_events
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


def _try_connect(base_url: str) -> bool:
    try:
        r = httpx.get(f"{base_url}/api/health", timeout=0.5)
        return r.status_code == 200
    except httpx.HTTPError:
        return False


def test_fortran_leading_space_tail_truncation_and_serial_concurrency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "env_configured.db"
    monkeypatch.setenv("JOB_SERVER_DB", str(db_path))
    monkeypatch.setenv("JOB_SERVER_CONCURRENCY", "1")
    app = create_app()

    noisy_py = (
        "import json, sys, time; "
        "print('X' * 12000, flush=True); "
        "print('E' * 12000, file=sys.stderr, flush=True); "
        "print('  @@PROGRESS ' + json.dumps({'pct': 60, 'current': 3, 'total': 5, 'msg': 'fortran spaced'}), flush=True); "
        "time.sleep(0.2); "
        "print('  @@RESULT ' + json.dumps({'median_seconds': 0.15, 'psi_iterations_total': 321}), flush=True)"
    )

    with TestClient(app) as client:
        assert client.get("/api/health").json()["db_path"] == str(db_path)

        batch = client.post(
            "/api/jobs/batch",
            json=[
                {
                    "suite": "serial-check",
                    "language": "fortran",
                    "phase": "standard",
                    "label": "F_serial_1",
                    "command": [sys.executable, "-c", noisy_py],
                },
                {
                    "suite": "serial-check",
                    "language": "fortran",
                    "phase": "standard",
                    "label": "F_serial_2",
                    "command": [sys.executable, "-c", "import time; time.sleep(0.2)"],
                },
            ],
        ).json()
        id1, id2 = batch["job_ids"]

        _wait_until(lambda: client.get("/api/health").json()["counts"]["completed"] == 2, timeout=15.0)
        j1 = client.get(f"/api/jobs/{id1}").json()
        j2 = client.get(f"/api/jobs/{id2}").json()

        # Leading-space Fortran-style protocol parsed cleanly
        assert j1["median_seconds"] == pytest.approx(0.15)
        assert j1["psi_iterations_total"] == 321
        # Rolling tails bounded to ~8KB and keep the most recent output
        assert len(j1["stdout_tail"]) <= 8192
        assert len(j1["stderr_tail"]) <= 8192
        assert "@@RESULT" in j1["stdout_tail"]
        # Strict non-overlapping serial execution under concurrency=1
        assert j2["started_at"] >= j1["finished_at"]

