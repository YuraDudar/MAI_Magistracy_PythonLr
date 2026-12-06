"""Транзакции SQLite для сдач, попыток и проверенных отчётов."""

import json
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from pathlib import Path

from school_lab.decisions import TeacherDecision
from school_lab.errors import AnalysisFailure
from school_lab.hashing import stable_hash, submission_hash
from school_lab.jobs import AnalysisInput, AnalysisJob, now
from school_lab.models import AnalysisReport, Submission

SCHEMA = """
CREATE TABLE IF NOT EXISTS submissions (
    id TEXT PRIMARY KEY, digest TEXT NOT NULL, payload TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS reports (id TEXT PRIMARY KEY, payload TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY, submission_id TEXT NOT NULL REFERENCES submissions(id),
    owner TEXT NOT NULL, request_key TEXT NOT NULL, fingerprint TEXT NOT NULL,
    payload TEXT NOT NULL, report_id TEXT REFERENCES reports(id),
    status TEXT GENERATED ALWAYS AS (json_extract(payload, '$.status')) STORED,
    UNIQUE(owner, request_key),
    CHECK ((status = 'succeeded') = (report_id IS NOT NULL))
);
CREATE TABLE IF NOT EXISTS decisions (
    id TEXT PRIMARY KEY, report_id TEXT NOT NULL REFERENCES reports(id), payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS decisions_report ON decisions(report_id);
CREATE TABLE IF NOT EXISTS calls (
    job_id TEXT REFERENCES jobs(id), number INTEGER, run TEXT NOT NULL, PRIMARY KEY(job_id, number)
);
CREATE INDEX IF NOT EXISTS calls_run ON calls(run);
CREATE TABLE IF NOT EXISTS events (
    job_id TEXT REFERENCES jobs(id), number INTEGER, payload TEXT NOT NULL, PRIMARY KEY(job_id, number)
);
CREATE INDEX IF NOT EXISTS jobs_fingerprint ON jobs(fingerprint, status);
CREATE INDEX IF NOT EXISTS jobs_submission ON jobs(submission_id);
"""


class JobStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        with self.connection() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def single_runner(self) -> Iterator[None]:
        """SQLite освобождает блокировку владельца даже при аварийном выходе."""
        with closing(sqlite3.connect(str(self.path) + ".runner", timeout=0)) as guard:
            guard.execute("BEGIN EXCLUSIVE")
            yield

    @contextmanager
    def connection(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("PRAGMA foreign_keys = ON")
            if write:
                db.execute("BEGIN IMMEDIATE")
            yield db

    def accept(self, submission: Submission) -> str:
        digest = submission_hash(submission)
        with self.connection(write=True) as db:
            row = db.execute(
                "SELECT digest FROM submissions WHERE id=?", (submission.submission_id,)
            ).fetchone()
            if row is None:
                db.execute(
                    "INSERT INTO submissions VALUES (?, ?, ?)",
                    (submission.submission_id, digest, submission.model_dump_json()),
                )
                return "accepted"
            if digest != row[0]:
                raise AnalysisFailure("conflict", "Идентификатор сдачи уже занят")
            return "duplicate"

    def submission(self, key: str) -> Submission | None:
        with self.connection() as db:
            row = db.execute("SELECT payload FROM submissions WHERE id=?", (key,)).fetchone()
        return Submission.model_validate_json(row[0]) if row else None

    def job(self, key: str) -> AnalysisJob | None:
        with self.connection() as db:
            row = db.execute("SELECT payload FROM jobs WHERE id=?", (key,)).fetchone()
        return AnalysisJob.model_validate_json(row[0]) if row else None

    def reserve(
        self, request: AnalysisInput, owner: str, key: str, run: str, check_capacity: Callable[[], None]
    ) -> tuple[AnalysisJob, bool]:
        """В одной транзакции проверяет повтор, кеш и номер следующей попытки."""
        job = AnalysisJob.pending(request)
        fingerprint = stable_hash(
            [job.submission_hash, job.analyzer_id, job.analyzer_version, job.config_hash]
        )
        with self.connection(write=True) as db:
            old = db.execute(
                "SELECT fingerprint, payload FROM jobs WHERE owner=? AND request_key=?", (owner, key)
            ).fetchone()
            if old:
                if old[0] != fingerprint:
                    raise AnalysisFailure("conflict", "Ключ уже использован с другой нагрузкой")
                return AnalysisJob.model_validate_json(old[1]), False
            cached = db.execute(
                "SELECT report_id, payload FROM jobs WHERE fingerprint=? AND status='succeeded' "
                "AND NOT EXISTS (SELECT 1 FROM reports WHERE reports.id=jobs.report_id "
                "AND json_extract(reports.payload,'$.analyzer_id')='manual-review') "
                "ORDER BY rowid LIMIT 1",
                (fingerprint,),
            ).fetchone()
            count = db.execute("SELECT COUNT(*) FROM jobs WHERE fingerprint=?", (fingerprint,)).fetchone()
            job = job.model_copy(update={"attempt_no": count[0] + 1, "mlflow_run": run})
            if cached:
                origin = AnalysisJob.model_validate_json(cached[1])
                job = job.model_copy(
                    update={
                        "status": "succeeded",
                        "cache_hit": True,
                        "report_id": cached[0],
                        "finished_at": now(),
                        "mlflow_run": origin.mlflow_run,
                    }
                )
            else:
                check_capacity()
            db.execute(
                "INSERT INTO jobs(id, submission_id, owner, request_key, fingerprint, payload, report_id) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    job.job_id,
                    job.submission_id,
                    owner,
                    key,
                    fingerprint,
                    job.model_dump_json(),
                    job.report_id,
                ),
            )
            return job, not job.cache_hit

    def report_submission(self, report_id: str) -> Submission | None:
        with self.connection() as db:
            row = db.execute(
                "SELECT s.payload FROM submissions s JOIN jobs j ON s.id=j.submission_id "
                "WHERE j.report_id=? LIMIT 1",
                (report_id,),
            ).fetchone()
        return Submission.model_validate_json(row[0]) if row else None

    def add_decision(self, decision: TeacherDecision) -> None:
        with self.connection(write=True) as db:
            db.execute(
                "INSERT INTO decisions VALUES (?,?,?)",
                (decision.decision_id, decision.report_id, decision.model_dump_json()),
            )

    def decisions(self, report_id: str) -> list[TeacherDecision]:
        with self.connection() as db:
            rows = db.execute("SELECT payload FROM decisions WHERE report_id=? ORDER BY rowid", (report_id,))
            return [TeacherDecision.model_validate_json(row[0]) for row in rows]

    def charge(self, job: AnalysisJob, number: int, budget: int) -> None:
        with self.connection(write=True) as db:
            used = db.execute("SELECT COUNT(*) FROM calls WHERE run=?", (job.mlflow_run,)).fetchone()[0]
            if used >= budget:
                raise AnalysisFailure("budget_exhausted", "Бюджет запуска исчерпан")
            db.execute("INSERT INTO calls VALUES (?,?,?)", (job.job_id, number, job.mlflow_run))

    def event(self, job_id: str, number: int, event: dict[str, object]) -> None:
        with self.connection(write=True) as db:
            db.execute("INSERT INTO events VALUES (?,?,?)", (job_id, number, json.dumps(event)))

    def summary(self) -> dict[str, object]:
        with self.connection() as db:
            statuses = dict(db.execute("SELECT status, COUNT(*) FROM jobs GROUP BY status"))
            calls, retries = db.execute(
                "SELECT COUNT(*), COUNT(*) FILTER (WHERE number>1) FROM calls"
            ).fetchone()
            ms = db.execute("SELECT SUM(json_extract(payload,'$.duration_ms')) FROM events").fetchone()[0]
            return {"jobs": statuses, "calls": calls, "retries": retries, "processing_ms": ms or 0}

    def save(self, job: AnalysisJob, report: AnalysisReport | None) -> None:
        if job.status == "pending":
            return
        with self.connection(write=True) as db:
            if report is not None:
                existing = db.execute(
                    "SELECT reports.payload FROM jobs JOIN reports ON report_id=reports.id WHERE jobs.id=?",
                    (job.job_id,),
                ).fetchone()
                if existing and AnalysisReport.model_validate_json(existing[0]) == report:
                    return
                manual = (
                    report.analyzer_id == "manual-review"
                    and report.review_required
                    and all(f.kind == "processing_error" for f in report.findings)
                    and bool(report.findings)
                )
                expected = (
                    job.submission_id,
                    job.submission_hash,
                    "manual-review" if manual else job.analyzer_id,
                    "1.0" if manual else job.analyzer_version,
                    job.config_hash,
                )
                if expected != (
                    report.submission_id,
                    report.submission_hash,
                    report.analyzer_id,
                    report.analyzer_version,
                    report.config_hash,
                ):
                    raise ValueError("Отчёт относится к другой попытке")
                db.execute("INSERT INTO reports VALUES (?, ?)", (report.report_id, report.model_dump_json()))
                job = job.model_copy(update={"report_id": report.report_id})
            updated = db.execute(
                "UPDATE jobs SET payload=?, report_id=? WHERE id=? AND status IN ('pending','running')",
                (job.model_dump_json(), job.report_id, job.job_id),
            )
            if updated.rowcount != 1:
                raise ValueError("Попытка отсутствует или уже завершена")

    def history(self, submission_id: str) -> list[AnalysisJob]:
        with self.connection() as db:
            rows = db.execute(
                "SELECT payload FROM jobs WHERE submission_id=? ORDER BY rowid", (submission_id,)
            )
            return [AnalysisJob.model_validate_json(row[0]) for row in rows]

    def reports(self, submission_id: str) -> list[AnalysisReport]:
        with self.connection() as db:
            rows = db.execute(
                "SELECT payload FROM reports WHERE id IN "
                "(SELECT report_id FROM jobs WHERE submission_id=?) ORDER BY rowid",
                (submission_id,),
            )
            return [AnalysisReport.model_validate_json(row[0]) for row in rows]

    def recover(self) -> int:
        """Прерванные попытки остаются в истории с причиной остановки."""
        with self.connection(write=True) as db:
            return db.execute(
                "UPDATE jobs SET payload=json_set(payload, '$.status', 'failed', "
                "'$.finished_at', ?, '$.error_code', 'interrupted') "
                "WHERE status IN ('pending','running')",
                (now(),),
            ).rowcount
