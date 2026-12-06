import asyncio
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pytest

from school_lab.api import Adapter, Principal, build_api
from school_lab.config import MLConfig
from school_lab.job_worker import analyze, run_process
from school_lab.jobs import AnalysisInput, Limits
from school_lab.models import AnalysisReport, Assignment, Submission


@dataclass
class Demo:
    path: Path
    assignments: dict[str, Assignment]
    submission: Submission
    tokens: dict[str, Principal] = field(default_factory=dict)

    def user(self, role: str) -> dict[str, str]:
        token = next(k for k, v in self.tokens.items() if v.subject == role)
        return {"Authorization": f"Bearer {token}"}

    @asynccontextmanager
    async def open(self, adapter: Adapter = run_process) -> AsyncIterator[httpx.AsyncClient]:
        app = build_api(
            self.path,
            self.assignments,
            MLConfig(mode="ml", feature_schema_version="features-v1"),
            self.tokens,
            Limits(concurrency_limit=1, queue_limit=0),
            adapter,
            run_id="test-run",
        )
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
        ):
            yield client


@pytest.fixture
def demo(tmp_path: Path, submission: Submission, assignment_map: dict[str, Assignment]) -> Demo:
    users = [
        Principal(role="student", subject=submission.student_id),
        Principal(role="student", subject="other"),
        Principal(role="teacher", subject="teacher", assignments=(submission.assignment_id,)),
        Principal(role="teacher", subject="outsider", assignments=("assignment-02",)),
    ]
    return Demo(
        tmp_path / "state.sqlite", assignment_map, submission, {secrets.token_urlsafe(): u for u in users}
    )


async def terminal(client: httpx.AsyncClient, url: str, headers: dict[str, str]) -> dict[str, Any]:
    async with asyncio.timeout(10):
        while True:
            result = (await client.get(url, headers=headers)).json()
            if result["status"] not in {"pending", "running"}:
                return dict(result)
            await asyncio.sleep(0)


def test_http_restart_and_permissions(demo: Demo) -> None:
    async def scenario() -> None:
        student = demo.user(demo.submission.student_id)
        teacher = demo.user("teacher")
        path = f"/submissions/{demo.submission.submission_id}"
        data = demo.submission.model_dump(mode="json")
        async with demo.open() as client:
            assert (await client.post("/submissions", json=data)).status_code == 401
            assert (await client.post("/submissions", headers=student, json=data)).json()[
                "status"
            ] == "accepted"
            key = student | {"Idempotency-Key": "one"}
            response = await client.post(path + "/analysis", headers=key, json={})
            assert response.status_code == 202
            job_url = "/jobs/" + response.json()["job_id"]
            done = await terminal(client, job_url, student)
            assert done["status"] == "succeeded" and done["mlflow_run"] == "runs:/test-run"
            report = (await client.get(path + "/reports", headers=teacher)).json()[0]
            assert report["report_id"] == done["report_id"]
            route = "/reports/" + report["report_id"]
            decisions = route + "/decisions"
            assert (await client.get(decisions, headers=teacher)).json() == []
            choice = {"outcome": "policy_violation", "rationale": " "}
            assert (await client.post(decisions, headers=teacher, json=choice)).status_code == 422
            choice.update(rationale="Внутренняя запись", feedback="Уточните решение")
            for headers in (student, demo.user("other"), demo.user("outsider")):
                assert (await client.post(decisions, headers=headers, json=choice)).status_code == 404
                assert (await client.get(decisions, headers=headers)).status_code == 404
            assert (await client.get(route + "/feedback", headers=demo.user("other"))).status_code == 404
            for outcome in ("needs_clarification", "no_issue"):
                choice["outcome"] = outcome
                saved = await client.post(decisions, headers=teacher, json=choice)
                assert saved.status_code == 201 and saved.json()["teacher_id"] == "teacher"
            assert (await client.get(route + "/feedback", headers=student)).json() == ["Уточните решение"] * 2
            for subject in ("other", "outsider"):
                headers = demo.user(subject)
                assert (await client.get(job_url, headers=headers)).status_code == 404
                forbidden = await client.get(
                    path + "/reports", headers=headers, params={"student_id": demo.submission.student_id}
                )
                assert forbidden.status_code == 404
                assert (await client.post(job_url + "/cancel", headers=headers)).status_code == 404
                assert (await client.post("/submissions", headers=headers, json=data)).status_code == 404
            wrong = await client.post(path + "/analysis", headers=key, json={"analyzer_id": "requirements"})
            assert wrong.status_code == 409
        async with demo.open() as client:
            assert [d["outcome"] for d in (await client.get(decisions, headers=teacher)).json()] == [
                "needs_clarification",
                "no_issue",
            ]
            assert (await client.get(job_url, headers=student)).json() == done
            assert (await client.get(path + "/jobs", headers=teacher)).json() == [done]
            assert (await client.get(path + "/reports", headers=student)).json() == [report]
            assert (await client.post(path + "/analysis", headers=key, json={})).json() == done
            hit = await client.post(path + "/analysis", headers=teacher | {"Idempotency-Key": "two"}, json={})
            assert hit.json()["cache_hit"] and hit.json()["report_id"] == done["report_id"]

    asyncio.run(scenario())


def test_http_capacity_cancel_and_retry(demo: Demo) -> None:
    async def scenario() -> None:
        started = asyncio.Event()
        calls = 0

        async def adapter(request: AnalysisInput) -> AnalysisReport:
            nonlocal calls
            calls += 1
            if calls == 1:
                started.set()
                await asyncio.Event().wait()
            if calls == 2:
                raise ConnectionError("Внутренняя диагностика провайдера")
            return analyze(request)

        student = demo.user(demo.submission.student_id)
        url = f"/submissions/{demo.submission.submission_id}/analysis"
        async with demo.open(adapter) as client:
            await client.post("/submissions", headers=student, json=demo.submission.model_dump(mode="json"))

            async def post(key: str) -> httpx.Response:
                return await client.post(url, headers=student | {"Idempotency-Key": key}, json={})

            first = (await post("a")).json()
            await asyncio.wait_for(started.wait(), 2)
            assert (await post("a")).json()["job_id"] == first["job_id"]
            assert (await post("b")).status_code == 429
            cancelled = await client.post(f"/jobs/{first['job_id']}/cancel", headers=student)
            assert cancelled.json()["status"] == "cancelled"
            second = (await post("b")).json()
            failed = await terminal(client, "/jobs/" + second["job_id"], student)
            assert failed["error_code"] == "adapter_unavailable"
            assert "провайдера" not in str(failed)
            assert (await post("b")).json() == failed
            third = (await post("c")).json()
            assert third["attempt_no"] == 3
            assert (await terminal(client, "/jobs/" + third["job_id"], student))["status"] == "succeeded"
            assert calls == 3

    asyncio.run(scenario())
