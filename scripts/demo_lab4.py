"""Сквозной сценарий релиза и замер задержки HTTP-заданий."""

import argparse
import asyncio
import json
import math
import os
import sqlite3
from pathlib import Path
from statistics import median
from time import perf_counter
from uuid import uuid4

import httpx

from school_lab.api import create_release
from school_lab.job_worker import run_process
from school_lab.jobs import AnalysisInput
from school_lab.models import AnalysisReport


async def scenario(client: httpx.AsyncClient, state: Path, repeats: int) -> dict[str, object]:
    tokens = json.loads((state / "access.json").read_text(encoding="utf-8"))
    student, teacher = (
        {"Authorization": "Bearer " + next(k for k, v in tokens.items() if v["role"] == role)}
        for role in ("student", "teacher")
    )
    sample = json.loads(Path("data/submissions.jsonl").read_text(encoding="utf-8").splitlines()[0])
    results: dict[str, object] = {}
    for name in ("requirements", "model-stub"):
        times = []
        jobs = []
        for i in range(repeats):
            submission = sample | {"submission_id": uuid4().hex}
            path = "/submissions/" + submission["submission_id"]
            (await client.post("/submissions", headers=student, json=submission)).raise_for_status()
            start = perf_counter()
            response = await client.post(
                path + "/analysis",
                headers=student | {"Idempotency-Key": uuid4().hex},
                json={"analyzer_id": name},
            )
            response.raise_for_status()
            job_id = response.json()["job_id"]
            async with asyncio.timeout(45):
                while True:
                    job = (await client.get("/jobs/" + job_id, headers=student)).raise_for_status().json()
                    if job["status"] not in ("pending", "running"):
                        break
                    await asyncio.sleep(0.01)
            times.append(round((perf_counter() - start) * 1000, 3))
            if job["status"] != "succeeded":
                raise RuntimeError(job["error_code"])
            jobs.append(job_id)
            report = (await client.get(path + "/reports", headers=teacher)).raise_for_status().json()[0]
            if report["analyzer_id"] != name:
                raise RuntimeError("Отчёт передан на ручной разбор из-за ошибки обработки")
            route = "/reports/" + report["report_id"]
            if i == 0:
                decision = {
                    "outcome": "needs_clarification",
                    "rationale": "Учебная проверка преподавателем",
                    "feedback": "Поясните выбор алгоритма",
                }
                (await client.post(route + "/decisions", headers=teacher, json=decision)).raise_for_status()
                feedback = (await client.get(route + "/feedback", headers=student)).raise_for_status().json()
                own = (await client.get(path + "/reports", headers=student)).raise_for_status().json()
                if feedback != [decision["feedback"]] or own != [report]:
                    raise RuntimeError("Обратная связь не совпала")
        with sqlite3.connect(state / "jobs.sqlite") as db:
            counts = [
                db.execute("SELECT COUNT(*) FROM calls WHERE job_id=?", (key,)).fetchone()[0] for key in jobs
            ]
        results[name] = {
            "jobs": repeats,
            "calls": sum(counts),
            "retries": sum(max(c - 1, 0) for c in counts),
            "latency_ms": times,
            "p50_ms": median(times),
            "p95_ms": sorted(times)[math.ceil(0.95 * repeats) - 1],
        }
    return results


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-process", action="store_true")
    parser.add_argument("--transient-once", action="store_true")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Требуется хотя бы один повтор")
    state = Path(os.environ.get("SCHOOL_STATE", "out/lab4"))
    if args.transient_once and not args.in_process:
        parser.error("Инъекция отказа доступна в режиме --in-process")
    attempted: set[str] = set()

    async def adapter(request: AnalysisInput) -> AnalysisReport:
        key = request.submission.submission_id
        if args.transient_once and key not in attempted:
            attempted.add(key)
            raise ConnectionError
        return await run_process(request)

    if args.in_process:
        app = create_release(adapter=adapter)
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://local") as client,
        ):
            results = await scenario(client, state, args.repeats)
    else:
        async with httpx.AsyncClient(base_url="http://127.0.0.1:8000", trust_env=False) as client:
            results = await scenario(client, state, args.repeats)
    data = json.dumps(
        {
            "transport": "ASGI" if args.in_process else "TCP",
            "transient_once": args.transient_once,
            "results": results,
        },
        indent=2,
    )
    if args.out:
        args.out.write_text(data + "\n", encoding="utf-8")
    print(data)


if __name__ == "__main__":
    asyncio.run(main())
