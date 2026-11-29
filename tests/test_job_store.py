import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

from school_lab.contracts import AnalysisContext
from school_lab.errors import AnalysisFailure
from school_lab.job_store import JobStore
from school_lab.job_worker import analyze
from school_lab.jobs import AnalysisInput, AnalysisJob, now
from school_lab.models import Submission


@pytest.fixture
def request_data(submission: Submission, context: AnalysisContext) -> AnalysisInput:
    return AnalysisInput(
        submission=submission, context=context, analyzer_id="requirements", analyzer_version="1.0"
    )


@pytest.fixture
def store(tmp_path: Path, submission: Submission) -> JobStore:
    result = JobStore(tmp_path / "lab3.sqlite")
    result.accept(submission)
    return result


def reserve(store: JobStore, request: AnalysisInput, key: str) -> AnalysisJob:
    return store.reserve(request, "student/1", key, "runs:/test", lambda: None)[0]


def test_rollback_after_report_insert(store: JobStore, request_data: AnalysisInput) -> None:
    job = reserve(store, request_data, "first")
    with store.connection(write=True) as db:
        db.execute(
            "CREATE TRIGGER stop_success BEFORE UPDATE ON jobs "
            "WHEN NEW.status='succeeded' BEGIN SELECT RAISE(ABORT, 'test'); END"
        )
    with pytest.raises(sqlite3.IntegrityError, match="test"):
        store.save(job.model_copy(update={"status": "succeeded"}), analyze(request_data))
    with store.connection() as db:
        assert db.execute("SELECT COUNT(*) FROM reports").fetchone() == (0,)
    assert store.job(job.job_id) == job


def test_restart_preserves_interrupted_attempts(store: JobStore, request_data: AnalysisInput) -> None:
    pending, running = (reserve(store, request_data, key) for key in ("p", "r"))
    store.save(running.model_copy(update={"status": "running", "started_at": now()}), None)
    reopened = JobStore(store.path)
    assert reopened.recover() == 2
    assert reopened.recover() == 0
    for job in (pending, running):
        saved = reopened.job(job.job_id)
        assert saved and saved.status == "failed" and saved.error_code == "interrupted" and saved.finished_at
    assert reserve(reopened, request_data, "r").job_id == running.job_id
    assert reserve(reopened, request_data, "new").attempt_no == 3


def test_duplicate_and_conflicting_submission(store: JobStore, submission: Submission) -> None:
    assert store.accept(submission) == "duplicate"
    with pytest.raises(AnalysisFailure, match="уже занят"):
        store.accept(submission.model_copy(update={"text": "Иное содержание"}))
    assert store.submission(submission.submission_id) == submission


def test_racing_key(store: JobStore, request_data: AnalysisInput) -> None:
    barrier = Barrier(5)

    def run(index: int) -> tuple[AnalysisJob, bool]:
        barrier.wait(timeout=5)
        return store.reserve(request_data, "student/1", "shared", "runs:/test", lambda: None)

    with ThreadPoolExecutor(5) as pool:
        results = list(pool.map(run, range(5)))
    assert len({job.job_id for job, _ in results}) == 1
    assert sum(new for _, new in results) == 1


def test_cache_versions_and_idempotency(store: JobStore, request_data: AnalysisInput) -> None:
    first = reserve(store, request_data, "one")
    report = analyze(request_data)
    store.save(first.model_copy(update={"status": "succeeded", "finished_at": now()}), report)
    cached = reserve(store, request_data, "two")
    assert cached.cache_hit and cached.report_id == report.report_id and cached.attempt_no == 2
    changed_assignment = request_data.context.assignment.model_copy(update={"allowed_template": "pass"})
    changed_context = request_data.context.model_copy(update={"assignment": changed_assignment})
    for i, other in enumerate(
        (
            request_data.model_copy(update={"analyzer_version": "2"}),
            request_data.model_copy(update={"context": changed_context}),
            request_data.model_copy(update={"analyzer_id": "model-stub"}),
        )
    ):
        with pytest.raises(AnalysisFailure, match="Ключ"):
            reserve(store, other, "one")
        new = reserve(store, other, f"changed-{i}")
        assert not new.cache_hit and new.status == "pending" and new.attempt_no == 1
    assert store.reports(first.submission_id) == [report]


def test_second_runner_cannot_recover_live_jobs(store: JobStore) -> None:
    with (
        store.single_runner(),
        pytest.raises(sqlite3.OperationalError, match="locked"),
        store.single_runner(),
    ):
        pytest.fail("Второй исполнитель захватил базу")
