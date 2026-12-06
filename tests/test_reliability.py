import asyncio
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from school_lab.contracts import AnalysisContext
from school_lab.errors import AnalysisFailure
from school_lab.job_store import JobStore
from school_lab.job_worker import analyze
from school_lab.jobs import AnalysisInput
from school_lab.models import AnalysisReport, Submission
from school_lab.provider import remote_analysis
from school_lab.reliability import RetryPolicy, reliable_analysis


@pytest.fixture
def request_ml(submission: Submission, context: AnalysisContext) -> AnalysisInput:
    from school_lab.config import MLConfig

    return AnalysisInput(
        submission=submission,
        context=context.model_copy(
            update={"config": MLConfig(mode="ml", feature_schema_version="features-v1")}
        ),
        analyzer_id="model-stub",
        analyzer_version="1.0",
    )


@pytest.mark.parametrize(
    ("failure", "calls", "error"),
    [
        ("timeout", 3, "timeout"),
        ("unavailable", 3, "adapter_unavailable"),
        ("budget", 1, "budget_exhausted"),
        ("length", 0, "input_too_long"),
        ("syntax", 0, "invalid_code"),
        ("secret", 1, "adapter_error"),
        ("recover", 2, None),
    ],
)
def test_retry_policy(
    tmp_path: Path,
    request_ml: AnalysisInput,
    failure: str,
    calls: int,
    error: str | None,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    store = JobStore(tmp_path / "jobs.db")
    if failure == "syntax":
        request_ml = request_ml.model_copy(
            update={"submission": request_ml.submission.model_copy(update={"code": "def ("})}
        )
    store.accept(request_ml.submission)
    job = store.reserve(request_ml, "student", "key", "run", lambda: None)[0]
    count = 0
    delays = []

    async def adapter(request: AnalysisInput) -> AnalysisReport:
        nonlocal count
        count += 1
        if failure == "recover" and count == 2:
            return analyze(request)
        if failure == "timeout":
            raise TimeoutError
        if failure == "secret":
            raise AnalysisFailure("secret-marker", "private-source-code")
        raise ConnectionError("secret-marker")

    async def pause(duration: float) -> None:
        delays.append(duration)

    policy = RetryPolicy(
        max_chars=1 if failure == "length" else 50000, call_budget=1 if failure == "budget" else 100
    )
    report = asyncio.run(reliable_analysis(job, request_ml, adapter, store, policy, lambda: 0.5, pause))
    assert count == calls == store.summary()["calls"]
    if calls == 3:
        assert delays == pytest.approx([0.075, 0.15])
    if error:
        assert report.review_required and report.analyzer_id == "manual-review"
        assert error in report.findings[0].explanation
    else:
        assert report.analyzer_id == "model-stub"
    assert "secret-marker" not in caplog.text and "private-source-code" not in caplog.text
    event = json.loads(caplog.records[-1].getMessage())
    assert set(event) == {
        "job_id",
        "correlation_id",
        "attempt_no",
        "duration_ms",
        "error_code",
        "analyzer_version",
        "status",
    }


@pytest.mark.parametrize("after_commit", [False, True])
def test_crash_window(tmp_path: Path, request_ml: AnalysisInput, after_commit: bool) -> None:
    db = tmp_path / "jobs.db"
    store = JobStore(db)
    store.accept(request_ml.submission)
    job = store.reserve(request_ml, "student", "one", "run", lambda: None)[0]
    child = """
import os,sys
from pathlib import Path
from school_lab.job_store import JobStore
from school_lab.jobs import AnalysisInput
from school_lab.job_worker import analyze
store=JobStore(Path(sys.argv[1]))
request=AnalysisInput.model_validate_json(sys.stdin.buffer.read())
job=store.job(sys.argv[2])
store.save(job.model_copy(update={'status':'running'}),None)
report=analyze(request)
if sys.argv[3]=='True':
    store.save(job.model_copy(update={'status':'succeeded'}),report)
os._exit(37)
"""
    proc = subprocess.run(
        [sys.executable, "-c", child, str(db), job.job_id, str(after_commit)],
        input=request_ml.model_dump_json().encode(),
        env=os.environ.copy(),
    )
    assert proc.returncode == 37
    store = JobStore(db)
    assert store.recover() == int(not after_commit)
    replay, schedule = store.reserve(request_ml, "student", "one", "run", lambda: None)
    assert replay.job_id == job.job_id and not schedule
    if after_commit:
        store.save(replay, store.reports(job.submission_id)[0])
    else:
        assert replay.error_code == "interrupted"
        replacement = store.reserve(request_ml, "student", "two", "run", lambda: None)[0]
        store.save(replacement.model_copy(update={"status": "succeeded"}), analyze(request_ml))
    assert len(store.reports(job.submission_id)) == 1


@pytest.mark.parametrize(
    ("fault", "error"),
    [
        ("json", "invalid_model_output"),
        ("artifact", "version_mismatch"),
        ("schema", "unsupported_schema_version"),
        ("evidence", "invalid_report"),
    ],
)
def test_provider_boundary(
    request_ml: AnalysisInput, monkeypatch: pytest.MonkeyPatch, fault: str, error: str
) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        if fault == "json":
            return httpx.Response(200, content=b"{")
        criteria = [
            {
                "requirement_id": r.requirement_id,
                "status": "satisfied",
                "explanation": "test",
                "evidence": [{"submission_id": "wrong", "field": "code", "start_line": 1, "end_line": 1}],
            }
            for r in request_ml.context.assignment.requirements
        ]
        return httpx.Response(
            200,
            json={
                "artifact_version": "old" if fault == "artifact" else "1.0",
                "feature_schema_version": "old" if fault == "schema" else "features-v1",
                "feedback": {"schema_version": 1, "criteria": criteria, "review_required": True},
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: client)
    with pytest.raises(AnalysisFailure) as exc:
        asyncio.run(remote_analysis("http://model.test", request_ml))
    assert exc.value.code == error
