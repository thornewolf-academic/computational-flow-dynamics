"""SQLite persistence layer for the CFD benchmark job queue server."""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = PROJECT_ROOT / "build" / "jobs.db"
TAIL_MAX_CHARS = 8192

TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled"})
VALID_STATUSES = frozenset({"queued", "running", "completed", "failed", "cancelled"})

_BASELINE_LABEL_RE = re.compile(
    r"(?:^|[_\-\s])(ref|reference|base|baseline)(?:$|[_\-\s])|_0+$",
    re.IGNORECASE,
)
_FALSY_FLAG_STRINGS = frozenset(
    {"0", "false", "none", "off", "no", "jacobi", "baseline", "default", "disabled", "o0", ""}
)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    suite TEXT NOT NULL DEFAULT 'default',
    language TEXT NOT NULL DEFAULT 'python',
    phase TEXT NOT NULL DEFAULT 'standard',
    label TEXT NOT NULL,
    flags_json TEXT NOT NULL DEFAULT '{}',
    command_json TEXT NOT NULL,
    env_json TEXT NOT NULL DEFAULT '{}',
    workdir TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'queued',
    progress REAL NOT NULL DEFAULT 0.0,
    progress_detail TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    exit_code INTEGER,
    elapsed_seconds REAL,
    median_seconds REAL,
    min_seconds REAL,
    seconds_per_step REAL,
    psi_iterations_total INTEGER,
    max_err_vs_jacobi_ref REAL,
    max_err_vs_exact_ref REAL,
    final_poisson_residual REAL,
    metrics_json TEXT,
    stdout_tail TEXT NOT NULL DEFAULT '',
    stderr_tail TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_jobs_status_id ON jobs(status, id);
CREATE INDEX IF NOT EXISTS idx_jobs_suite ON jobs(suite);
CREATE INDEX IF NOT EXISTS idx_jobs_lang_phase ON jobs(language, phase);
CREATE INDEX IF NOT EXISTS idx_jobs_label ON jobs(label);
"""


def get_default_db_path() -> Path:
    env_path = os.environ.get("JOB_SERVER_DB")
    if env_path:
        return Path(env_path).expanduser()
    return DEFAULT_DB_PATH


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _safe_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _truncate_tail(text: str | None, max_chars: int = TAIL_MAX_CHARS) -> str:
    if not text:
        return ""
    if len(text) <= max_chars:
        return text
    return text[-max_chars:]


def _json_loads_safe(raw: str | None, default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return default


def _sanitize_json_value(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_value(v) for v in obj]
    return obj


def _extract_metric_float(metrics: dict[str, Any], *keys: str) -> float | None:
    for key in keys:
        if key in metrics:
            val = _safe_float(metrics[key])
            if val is not None:
                return val
    return None


def _extract_metric_int(metrics: dict[str, Any], *keys: str) -> int | None:
    for key in keys:
        if key in metrics:
            val = _safe_int(metrics[key])
            if val is not None:
                return val
    return None


def _job_timing_seconds(job: dict[str, Any]) -> float | None:
    median = _safe_float(job.get("median_seconds"))
    if median is not None and median > 0.0:
        return median
    elapsed = _safe_float(job.get("elapsed_seconds"))
    if elapsed is not None and elapsed > 0.0:
        return elapsed
    return None


def _is_explicit_baseline(job: dict[str, Any]) -> bool:
    flags = job.get("flags") or {}
    metrics = job.get("metrics") or {}
    return bool(
        flags.get("is_baseline")
        or flags.get("baseline")
        or (isinstance(metrics, dict) and metrics.get("is_baseline"))
    )


def _is_zero_flags(flags: dict[str, Any]) -> bool:
    if not isinstance(flags, dict) or not flags:
        return False
    for val in flags.values():
        if isinstance(val, bool):
            if val:
                return False
        elif isinstance(val, (int, float)):
            if val != 0:
                return False
        elif isinstance(val, str):
            if val.strip().lower() not in _FALSY_FLAG_STRINGS:
                return False
        elif val is not None:
            return False
    return True


def _has_baseline_label(label: str) -> bool:
    return bool(_BASELINE_LABEL_RE.search(label or ""))


def _pick_baseline_job(candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
    timed = [j for j in candidates if j.get("status") == "completed" and _job_timing_seconds(j) is not None]
    if not timed:
        return None
    timed.sort(key=lambda j: j["id"])

    for j in timed:
        if _is_explicit_baseline(j):
            return j
    for j in timed:
        if _is_zero_flags(j.get("flags") or {}) and _has_baseline_label(j.get("label", "")):
            return j
    for j in timed:
        if _is_zero_flags(j.get("flags") or {}):
            return j
    for j in timed:
        if _has_baseline_label(j.get("label", "")):
            return j
    return timed[0]


def _pick_language_baseline(jobs_for_lang: list[dict[str, Any]]) -> dict[str, Any] | None:
    timed = [j for j in jobs_for_lang if j.get("status") == "completed" and _job_timing_seconds(j) is not None]
    if not timed:
        return None
    ref_jobs = [j for j in timed if (j.get("phase") or "").lower() == "reference"]
    if ref_jobs:
        return _pick_baseline_job(ref_jobs)
    std_jobs = [j for j in timed if (j.get("phase") or "").lower() == "standard"]
    if std_jobs:
        return _pick_baseline_job(std_jobs)
    return _pick_baseline_job(timed)


class JobDatabase:
    """Thread-safe SQLite store for job queue state and benchmark results."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = Path(db_path).expanduser() if db_path is not None else get_default_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = self._open_connection()
        self.init_db()

    def _open_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=15.0,
            check_same_thread=False,
            isolation_level=None,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=10000;")
        return conn

    def init_db(self) -> None:
        with self._lock:
            self._conn.executescript(SCHEMA_SQL)

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None  # type: ignore[assignment]

    def _row_to_dict(self, row: sqlite3.Row, include_logs: bool = True) -> dict[str, Any]:
        d = dict(row)
        d["flags"] = _json_loads_safe(d.get("flags_json"), {})
        d["command"] = _json_loads_safe(d.get("command_json"), [])
        d["env"] = _json_loads_safe(d.get("env_json"), {})
        d["metrics"] = _json_loads_safe(d.get("metrics_json"), None)
        if not include_logs:
            d.pop("stdout_tail", None)
            d.pop("stderr_tail", None)
        return d

    def _prepare_job_tuple(self, spec: dict[str, Any], created_at: str) -> tuple[Any, ...]:
        suite = str(spec.get("suite") or "default").strip()
        language = str(spec.get("language") or "python").strip().lower()
        phase = str(spec.get("phase") or "standard").strip().lower()
        label = str(spec["label"]).strip()
        flags = spec.get("flags") or {}
        command = [str(tok) for tok in spec["command"]]
        env = {str(k): str(v) for k, v in (spec.get("env") or {}).items()}
        workdir = str(spec.get("workdir") or PROJECT_ROOT)
        return (
            suite,
            language,
            phase,
            label,
            json.dumps(_sanitize_json_value(flags)),
            json.dumps(command),
            json.dumps(env),
            workdir,
            "queued",
            0.0,
            "Queued",
            created_at,
        )

    def enqueue_job(self, spec: dict[str, Any]) -> dict[str, Any]:
        created_at = utc_now_iso()
        params = self._prepare_job_tuple(spec, created_at)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cur = self._conn.execute(
                    """
                    INSERT INTO jobs (
                        suite, language, phase, label,
                        flags_json, command_json, env_json, workdir,
                        status, progress, progress_detail, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    params,
                )
                job_id = cur.lastrowid
                row = self._conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            return self._row_to_dict(row)

    def enqueue_batch(self, specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not specs:
            return []
        created_at = utc_now_iso()
        rows_to_insert = [self._prepare_job_tuple(spec, created_at) for spec in specs]
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                inserted_ids: list[int] = []
                for params in rows_to_insert:
                    cur = self._conn.execute(
                        """
                        INSERT INTO jobs (
                            suite, language, phase, label,
                            flags_json, command_json, env_json, workdir,
                            status, progress, progress_detail, created_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        params,
                    )
                    inserted_ids.append(int(cur.lastrowid))
                placeholders = ",".join("?" for _ in inserted_ids)
                rows = self._conn.execute(
                    f"SELECT * FROM jobs WHERE id IN ({placeholders}) ORDER BY id ASC",
                    inserted_ids,
                ).fetchall()
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            return [self._row_to_dict(r) for r in rows]

    def recover_stale_running_jobs(self, mode: str = "requeue") -> int:
        now = utc_now_iso()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                if mode == "fail":
                    cur = self._conn.execute(
                        """
                        UPDATE jobs
                        SET status = 'failed',
                            progress_detail = 'Marked failed after server restart',
                            finished_at = ?
                        WHERE status = 'running'
                        """,
                        (now,),
                    )
                else:
                    cur = self._conn.execute(
                        """
                        UPDATE jobs
                        SET status = 'queued',
                            progress = 0.0,
                            progress_detail = 'Requeued after server restart',
                            started_at = NULL
                        WHERE status = 'running'
                        """
                    )
                count = cur.rowcount
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            return int(count)

    def claim_next_queued_job(self) -> dict[str, Any] | None:
        now = utc_now_iso()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT id FROM jobs WHERE status = 'queued' ORDER BY id ASC LIMIT 1"
                ).fetchone()
                if row is None:
                    self._conn.execute("COMMIT")
                    return None
                job_id = int(row["id"])
                self._conn.execute(
                    """
                    UPDATE jobs
                    SET status = 'running',
                        started_at = ?,
                        progress = 0.0,
                        progress_detail = 'Starting...'
                    WHERE id = ? AND status = 'queued'
                    """,
                    (now, job_id),
                )
                updated = self._conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            return self._row_to_dict(updated) if updated is not None else None

    def update_progress(self, job_id: int, progress: float, progress_detail: str) -> dict[str, Any] | None:
        pct = _safe_float(progress)
        if pct is None:
            pct = 0.0
        pct = max(0.0, min(100.0, pct))
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    """
                    UPDATE jobs
                    SET progress = ?, progress_detail = ?
                    WHERE id = ? AND status = 'running'
                    """,
                    (pct, str(progress_detail or ""), job_id),
                )
                row = self._conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            return self._row_to_dict(row) if row is not None else None

    def complete_job(
        self,
        job_id: int,
        *,
        status: str,
        exit_code: int | None,
        elapsed_seconds: float,
        stdout_tail: str,
        stderr_tail: str,
        result_metrics: dict[str, Any] | None = None,
        progress: float | None = None,
        progress_detail: str | None = None,
    ) -> dict[str, Any] | None:
        finished_at = utc_now_iso()
        elapsed = _safe_float(elapsed_seconds)
        sanitized_metrics = _sanitize_json_value(result_metrics) if isinstance(result_metrics, dict) else None
        metrics_json = json.dumps(sanitized_metrics) if sanitized_metrics is not None else None

        median_seconds = None
        min_seconds = None
        seconds_per_step = None
        psi_iterations_total = None
        max_err_vs_jacobi_ref = None
        max_err_vs_exact_ref = None
        final_poisson_residual = None

        if sanitized_metrics is not None:
            median_seconds = _extract_metric_float(sanitized_metrics, "median_seconds", "median_s")
            if median_seconds is None:
                med_ms = _extract_metric_float(sanitized_metrics, "median_ms")
                if med_ms is not None:
                    median_seconds = med_ms / 1000.0
            min_seconds = _extract_metric_float(sanitized_metrics, "min_seconds", "min_s")
            if min_seconds is None:
                mn_ms = _extract_metric_float(sanitized_metrics, "min_ms")
                if mn_ms is not None:
                    min_seconds = mn_ms / 1000.0
            seconds_per_step = _extract_metric_float(sanitized_metrics, "seconds_per_step", "s_per_step")
            if seconds_per_step is None:
                ms_step = _extract_metric_float(sanitized_metrics, "ms_per_step")
                if ms_step is not None:
                    seconds_per_step = ms_step / 1000.0
            psi_iterations_total = _extract_metric_int(
                sanitized_metrics, "psi_iterations_total", "psi_iters_total", "psi_iterations"
            )
            max_err_vs_jacobi_ref = _extract_metric_float(
                sanitized_metrics, "max_err_vs_jacobi_ref", "err_vs_jacobi_ref", "max_err_jacobi"
            )
            max_err_vs_exact_ref = _extract_metric_float(
                sanitized_metrics, "max_err_vs_exact_ref", "err_vs_exact_ref", "max_err_exact"
            )
            final_poisson_residual = _extract_metric_float(
                sanitized_metrics, "final_poisson_residual", "poisson_residual"
            )

        out_tail = _truncate_tail(stdout_tail)
        err_tail = _truncate_tail(stderr_tail)

        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
                if existing is None:
                    self._conn.execute("COMMIT")
                    return None

                final_progress = progress
                if final_progress is None:
                    final_progress = 100.0 if status == "completed" else float(existing["progress"])
                final_progress = max(0.0, min(100.0, float(final_progress)))

                final_detail = progress_detail if progress_detail is not None else str(existing["progress_detail"])

                self._conn.execute(
                    """
                    UPDATE jobs
                    SET status = ?,
                        progress = ?,
                        progress_detail = ?,
                        finished_at = ?,
                        exit_code = ?,
                        elapsed_seconds = ?,
                        median_seconds = ?,
                        min_seconds = ?,
                        seconds_per_step = ?,
                        psi_iterations_total = ?,
                        max_err_vs_jacobi_ref = ?,
                        max_err_vs_exact_ref = ?,
                        final_poisson_residual = ?,
                        metrics_json = ?,
                        stdout_tail = ?,
                        stderr_tail = ?
                    WHERE id = ?
                    """,
                    (
                        status,
                        final_progress,
                        final_detail,
                        finished_at,
                        exit_code,
                        elapsed,
                        median_seconds,
                        min_seconds,
                        seconds_per_step,
                        psi_iterations_total,
                        max_err_vs_jacobi_ref,
                        max_err_vs_exact_ref,
                        final_poisson_residual,
                        metrics_json,
                        out_tail,
                        err_tail,
                        job_id,
                    ),
                )
                row = self._conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            return self._row_to_dict(row) if row is not None else None

    def get_job(self, job_id: int, include_logs: bool = True) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return self._row_to_dict(row, include_logs=include_logs) if row is not None else None

    def list_jobs(
        self,
        *,
        suite: str | None = None,
        language: str | None = None,
        phase: str | None = None,
        status: str | None = None,
        search: str | None = None,
        limit: int | None = None,
        include_logs: bool = True,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if suite:
            clauses.append("suite = ?")
            params.append(suite)
        if language:
            clauses.append("LOWER(language) = LOWER(?)")
            params.append(language)
        if phase:
            clauses.append("LOWER(phase) = LOWER(?)")
            params.append(phase)
        if status:
            clauses.append("LOWER(status) = LOWER(?)")
            params.append(status)
        if search:
            like = f"%{search}%"
            clauses.append("(label LIKE ? OR suite LIKE ? OR flags_json LIKE ? OR command_json LIKE ?)")
            params.extend([like, like, like, like])

        sql = "SELECT * FROM jobs"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY id ASC"
        if limit is not None and limit > 0:
            sql += " LIMIT ?"
            params.append(int(limit))

        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [self._row_to_dict(r, include_logs=include_logs) for r in rows]

    def cancel_job(self, job_id: int) -> tuple[dict[str, Any] | None, str]:
        now = utc_now_iso()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
                if row is None:
                    self._conn.execute("COMMIT")
                    return None, "not_found"
                current_status = row["status"]
                if current_status == "queued":
                    self._conn.execute(
                        """
                        UPDATE jobs
                        SET status = 'cancelled',
                            finished_at = ?,
                            progress_detail = 'Cancelled before start'
                        WHERE id = ?
                        """,
                        (now, job_id),
                    )
                    updated = self._conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
                    self._conn.execute("COMMIT")
                    return self._row_to_dict(updated), "cancelled_queued"
                if current_status == "running":
                    self._conn.execute(
                        "UPDATE jobs SET progress_detail = 'Cancelling...' WHERE id = ?",
                        (job_id,),
                    )
                    updated = self._conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
                    self._conn.execute("COMMIT")
                    return self._row_to_dict(updated), "cancelling_running"
                self._conn.execute("COMMIT")
                return self._row_to_dict(row), "already_terminal"
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def retry_job(self, job_id: int) -> tuple[dict[str, Any] | None, str]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
                if row is None:
                    self._conn.execute("COMMIT")
                    return None, "not_found"
                if row["status"] not in ("failed", "cancelled"):
                    self._conn.execute("COMMIT")
                    return self._row_to_dict(row), "invalid_state"
                self._conn.execute(
                    """
                    UPDATE jobs
                    SET status = 'queued',
                        progress = 0.0,
                        progress_detail = 'Requeued for retry',
                        started_at = NULL,
                        finished_at = NULL,
                        exit_code = NULL,
                        elapsed_seconds = NULL,
                        median_seconds = NULL,
                        min_seconds = NULL,
                        seconds_per_step = NULL,
                        psi_iterations_total = NULL,
                        max_err_vs_jacobi_ref = NULL,
                        max_err_vs_exact_ref = NULL,
                        final_poisson_residual = NULL,
                        metrics_json = NULL,
                        stdout_tail = '',
                        stderr_tail = ''
                    WHERE id = ?
                    """,
                    (job_id,),
                )
                updated = self._conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
                self._conn.execute("COMMIT")
                return self._row_to_dict(updated), "requeued"
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def clear_jobs(self, suite: str | None = None) -> int:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                if suite:
                    cur = self._conn.execute("DELETE FROM jobs WHERE suite = ?", (suite,))
                else:
                    cur = self._conn.execute("DELETE FROM jobs")
                deleted = int(cur.rowcount)
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            return deleted

    def get_counts(self) -> dict[str, int]:
        counts = {
            "total": 0,
            "queued": 0,
            "running": 0,
            "completed": 0,
            "failed": 0,
            "cancelled": 0,
        }
        with self._lock:
            rows = self._conn.execute("SELECT status, COUNT(*) AS cnt FROM jobs GROUP BY status").fetchall()
        for r in rows:
            st = str(r["status"])
            cnt = int(r["cnt"])
            if st in counts:
                counts[st] = cnt
            counts["total"] += cnt
        return counts

    def get_summary(self) -> dict[str, Any]:
        jobs = self.list_jobs(include_logs=False)
        counts = {
            "total": len(jobs),
            "queued": 0,
            "running": 0,
            "completed": 0,
            "failed": 0,
            "cancelled": 0,
        }
        progress_accum = 0.0
        by_lang: dict[str, list[dict[str, Any]]] = {}
        by_lang_phase: dict[tuple[str, str], list[dict[str, Any]]] = {}

        for j in jobs:
            st = j["status"]
            if st in counts:
                counts[st] += 1
            if st in TERMINAL_STATUSES:
                progress_accum += 100.0
            elif st == "running":
                progress_accum += max(0.0, min(100.0, float(j.get("progress") or 0.0)))

            lang = (j.get("language") or "unknown").lower()
            phase = (j.get("phase") or "unknown").lower()
            by_lang.setdefault(lang, []).append(j)
            by_lang_phase.setdefault((lang, phase), []).append(j)

        overall_progress = round(progress_accum / len(jobs), 2) if jobs else 0.0

        language_baselines: dict[str, dict[str, Any]] = {}
        for lang, lang_jobs in sorted(by_lang.items()):
            base_job = _pick_language_baseline(lang_jobs)
            if base_job is not None:
                language_baselines[lang] = {
                    "job_id": base_job["id"],
                    "label": base_job["label"],
                    "phase": base_job["phase"],
                    "time_seconds": _job_timing_seconds(base_job),
                }

        phase_order = {"reference": 0, "standard": 1, "numerical": 2}
        sorted_keys = sorted(
            by_lang_phase.keys(),
            key=lambda k: (k[0], phase_order.get(k[1], 99), k[1]),
        )

        groups: list[dict[str, Any]] = []
        jobs_by_id: dict[str, dict[str, Any]] = {}
        best_by_language: dict[str, dict[str, Any]] = {}

        for lang, phase in sorted_keys:
            g_jobs = by_lang_phase[(lang, phase)]
            g_counts = {
                "total": len(g_jobs),
                "queued": 0,
                "running": 0,
                "completed": 0,
                "failed": 0,
                "cancelled": 0,
            }
            for j in g_jobs:
                if j["status"] in g_counts:
                    g_counts[j["status"]] += 1

            phase_base = _pick_baseline_job(g_jobs)
            phase_base_time = _job_timing_seconds(phase_base) if phase_base else None
            lang_base_info = language_baselines.get(lang)
            lang_base_time = lang_base_info["time_seconds"] if lang_base_info else None

            enriched_jobs: list[dict[str, Any]] = []
            best_job_entry: dict[str, Any] | None = None

            for j in g_jobs:
                t_sec = _job_timing_seconds(j) if j["status"] == "completed" else None
                sp_phase = (
                    round(phase_base_time / t_sec, 4)
                    if (t_sec is not None and t_sec > 0.0 and phase_base_time is not None)
                    else None
                )
                sp_lang = (
                    round(lang_base_time / t_sec, 4)
                    if (t_sec is not None and t_sec > 0.0 and lang_base_time is not None)
                    else None
                )
                entry = {
                    "id": j["id"],
                    "label": j["label"],
                    "suite": j["suite"],
                    "language": lang,
                    "phase": phase,
                    "status": j["status"],
                    "flags": j["flags"],
                    "time_seconds": t_sec,
                    "median_seconds": j["median_seconds"],
                    "min_seconds": j["min_seconds"],
                    "seconds_per_step": j["seconds_per_step"],
                    "elapsed_seconds": j["elapsed_seconds"],
                    "psi_iterations_total": j["psi_iterations_total"],
                    "max_err_vs_jacobi_ref": j["max_err_vs_jacobi_ref"],
                    "max_err_vs_exact_ref": j["max_err_vs_exact_ref"],
                    "final_poisson_residual": j["final_poisson_residual"],
                    "speedup_vs_phase_baseline": sp_phase,
                    "speedup_vs_language_baseline": sp_lang,
                }
                enriched_jobs.append(entry)
                jobs_by_id[str(j["id"])] = {
                    "time_seconds": t_sec,
                    "speedup_vs_phase_baseline": sp_phase,
                    "speedup_vs_language_baseline": sp_lang,
                }

                if t_sec is not None:
                    if best_job_entry is None or t_sec < best_job_entry["time_seconds"]:
                        best_job_entry = entry

                    prev_lang_best = best_by_language.get(lang)
                    if prev_lang_best is None or t_sec < prev_lang_best["time_seconds"]:
                        best_by_language[lang] = {
                            "job_id": j["id"],
                            "label": j["label"],
                            "phase": phase,
                            "time_seconds": t_sec,
                            "speedup_vs_language_baseline": sp_lang,
                            "speedup_vs_phase_baseline": sp_phase,
                        }

            groups.append(
                {
                    "language": lang,
                    "phase": phase,
                    "counts": g_counts,
                    "baseline_job_id": phase_base["id"] if phase_base else None,
                    "baseline_label": phase_base["label"] if phase_base else None,
                    "baseline_seconds": phase_base_time,
                    "best_job_id": best_job_entry["id"] if best_job_entry else None,
                    "best_label": best_job_entry["label"] if best_job_entry else None,
                    "best_seconds": best_job_entry["time_seconds"] if best_job_entry else None,
                    "best_speedup_vs_phase_baseline": (
                        best_job_entry["speedup_vs_phase_baseline"] if best_job_entry else None
                    ),
                    "best_speedup_vs_language_baseline": (
                        best_job_entry["speedup_vs_language_baseline"] if best_job_entry else None
                    ),
                    "jobs": enriched_jobs,
                }
            )

        return {
            "counts": counts,
            "overall_progress": overall_progress,
            "language_baselines": language_baselines,
            "best_by_language": best_by_language,
            "groups": groups,
            "jobs_by_id": jobs_by_id,
        }
