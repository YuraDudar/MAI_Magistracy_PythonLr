import asyncio
import sys
from functools import partial
from typing import Any

import pytest

from school_lab.contracts import AnalysisContext
from school_lab.errors import AnalysisFailure
from school_lab.executor import JobExecutor
from school_lab.job_worker import analyze, run_process
from school_lab.jobs import AnalysisInput, AnalysisJob, Limits
from school_lab.models import AnalysisReport, Submission


@pytest.fixture
def analysis_input(submission: Submission, context: AnalysisContext) -> AnalysisInput:
    return AnalysisInput(
        submission=submission, context=context, analyzer_id="model-stub", analyzer_version="1.0"
    )


class Gate:
    """Тестовый адаптер держит вызовы на барьере до разрешения теста."""

    def __init__(self, report: AnalysisReport, target: int = 1) -> None:
        self.report = report
        self.target = target
        self.ready = asyncio.Event()
        self.release = asyncio.Event()
        self.active = self.peak = 0

    async def run(self, error: str | None = None) -> AnalysisReport:
        self.active += 1
        self.peak = max(self.active, self.peak)
        if self.active == self.target:
            self.ready.set()
        try:
            await self.release.wait()
            if error:
                raise AnalysisFailure(error, "Тестовый сбой")
            return self.report
        finally:
            self.active -= 1


class History:
    def __init__(self) -> None:
        self.jobs: dict[str, AnalysisJob] = {}
        self.reports: dict[str, AnalysisReport] = {}

    def save(self, job: AnalysisJob, report: AnalysisReport | None) -> None:
        self.jobs[job.job_id] = job
        if report:
            self.reports[job.job_id] = report


def test_twenty_with_limit_three(analysis_input: AnalysisInput) -> None:
    async def scenario() -> None:
        gate = Gate(analyze(analysis_input), 3)
        history = History()
        runner = JobExecutor(Limits(concurrency_limit=3, queue_limit=17), history.save)
        jobs = [AnalysisJob.pending(analysis_input) for _ in range(20)]
        errors = ["adapter_unavailable", "invalid_model_output"]
        for i, job in enumerate(jobs):
            runner.submit(job, partial(gate.run, errors[i] if i < len(errors) else None))
        with pytest.raises(AnalysisFailure, match="Очередь заполнена"):
            runner.submit(AnalysisJob.pending(analysis_input), gate.run)
        await asyncio.wait_for(gate.ready.wait(), 2)
        gate.release.set()
        await runner.join()
        assert (gate.peak, gate.active, len(history.reports)) == (3, 0, 18)
        for i, job in enumerate(jobs):
            saved = history.jobs[job.job_id]
            assert saved.status == ("failed" if i < 2 else "succeeded")
            assert saved.error_code == (errors[i] if i < 2 else None)
            assert saved.started_at and saved.finished_at
        await runner.close()

    asyncio.run(scenario())


def test_cancel_before_and_during_execution(analysis_input: AnalysisInput) -> None:
    async def scenario() -> None:
        gate = Gate(analyze(analysis_input))
        history = History()
        runner = JobExecutor(Limits(concurrency_limit=1, queue_limit=1), history.save)
        a, b, c = (AnalysisJob.pending(analysis_input) for _ in range(3))
        runner.submit(a, gate.run)
        runner.submit(b, gate.run)
        await asyncio.wait_for(gate.ready.wait(), 2)
        runner.cancel(b.job_id)
        runner.submit(c, gate.run)
        runner.cancel(a.job_id)
        await runner.close()
        assert history.jobs[a.job_id].started_at
        assert history.jobs[b.job_id].started_at is None
        assert all(j.status == "cancelled" for j in history.jobs.values())
        assert gate.active == 0
        with pytest.raises(AnalysisFailure, match="остановлен"):
            runner.submit(AnalysisJob.pending(analysis_input), gate.run)

    asyncio.run(scenario())


def test_timeout_releases_slot(analysis_input: AnalysisInput) -> None:
    async def scenario() -> None:
        gate = Gate(analyze(analysis_input))
        history = History()
        runner = JobExecutor(Limits(concurrency_limit=1, timeout_seconds=0.03), history.save)
        job = AnalysisJob.pending(analysis_input)
        runner.submit(job, gate.run)
        await asyncio.wait_for(runner.join(), 2)
        assert history.jobs[job.job_id].status == "timed_out"
        assert history.jobs[job.job_id].error_code == "timeout"
        assert gate.active == 0
        await runner.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("name", ["requirements", "model-stub"])
def test_process_returns_versioned_report(analysis_input: AnalysisInput, name: str) -> None:
    report = asyncio.run(run_process(analysis_input.model_copy(update={"analyzer_id": name})))
    assert report.config_hash == analysis_input.context.config_hash
    assert report.analyzer_id == name


def test_cancel_reaps_blocked_process(analysis_input: AnalysisInput, monkeypatch: pytest.MonkeyPatch) -> None:
    async def scenario() -> None:
        started = asyncio.Event()
        processes: list[asyncio.subprocess.Process] = []
        spawn = asyncio.create_subprocess_exec

        async def start_blocked(*args: str, **kwargs: Any) -> asyncio.subprocess.Process:
            process = await spawn(
                sys.executable, "-c", "import threading; threading.Event().wait()", **kwargs
            )
            processes.append(process)
            started.set()
            return process

        monkeypatch.setattr(asyncio, "create_subprocess_exec", start_blocked)
        task = asyncio.create_task(run_process(analysis_input))
        await asyncio.wait_for(started.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 5)
        assert processes[0].returncode is not None

    asyncio.run(scenario())
