"""Пакетный запуск на фиксированных сдачах с замером задержки и пропускной способности."""

import argparse
import asyncio
import json
import math
import platform
import statistics
import time
import tomllib
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from functools import partial
from itertools import batched
from pathlib import Path

from school_lab.config import load_config
from school_lab.contracts import AnalysisContext
from school_lab.errors import AnalysisFailure
from school_lab.executor import JobExecutor
from school_lab.hashing import stable_hash
from school_lab.job_worker import analyze, run_process
from school_lab.jobs import AnalysisInput, AnalysisJob, Limits
from school_lab.models import AnalysisReport
from school_lab.parsing import load_assignments
from school_lab.pipeline import read_submissions
from school_lab.services import RecordError
from school_lab.sources import JSONLSource


@dataclass(frozen=True)
class Case:
    analyzer: str
    backend: str
    concurrency: int
    batch_size: int
    delay_ms: int = 0


def inputs() -> list[AnalysisInput]:
    config = load_config(Path("configs/ml.toml"))
    assignments = {a.assignment_id: a for a in load_assignments(Path("data/assignments.json"))}
    errors: list[RecordError] = []
    records = list(read_submissions(JSONLSource(Path("data/lab2/tune.jsonl")), errors))
    if errors or len(records) < 20:
        raise ValueError("Нужны 20 корректных сдач")
    return [
        AnalysisInput(
            submission=s,
            context=AnalysisContext(assignment=assignments[s.assignment_id], config=config),
            analyzer_id="model-stub",
            analyzer_version="1.0",
        )
        for _, s in records[:20]
    ]


async def perform(request: AnalysisInput, case: Case) -> AnalysisReport:
    if case.backend == "process":
        return await run_process(request)
    if case.backend == "thread":

        def blocking() -> AnalysisReport:
            if case.delay_ms:
                time.sleep(case.delay_ms / 1000)
            return analyze(request)

        return await asyncio.to_thread(blocking)
    await asyncio.sleep(case.delay_ms / 1000)
    return analyze(request)


@dataclass
class Sample:
    wall_s: float
    latency_ms: list[float]
    errors: int
    review_required: int
    output_hash: str


async def measure(items: Sequence[AnalysisInput], case: Case, limits: Limits) -> Sample:
    starts: dict[str, float] = {}
    latency: list[float] = []
    results: dict[str, object] = {}
    errors = reviews = 0

    def save(job: AnalysisJob, report: AnalysisReport | None) -> None:
        nonlocal errors, reviews
        if job.finished_at:
            latency.append((time.perf_counter() - starts[job.job_id]) * 1000)
            if report:
                reviews += report.review_required
                results[job.submission_id] = report.model_dump(
                    mode="json", exclude={"report_id", "created_at"}
                )
            else:
                errors += 1
                results[job.submission_id] = job.error_code

    settings = Limits(
        concurrency_limit=case.concurrency,
        queue_limit=limits.queue_limit,
        batch_size=case.batch_size,
        timeout_seconds=limits.timeout_seconds,
    )
    runner = JobExecutor(settings, save)
    began = time.perf_counter()
    try:
        for batch in batched(items, settings.batch_size):
            for item in batch:
                request = item.model_copy(update={"analyzer_id": case.analyzer})
                job = AnalysisJob.pending(request)
                starts[job.job_id] = time.perf_counter()
                try:
                    runner.submit(job, partial(perform, request, case))
                except AnalysisFailure as exc:
                    if exc.code != "queue_full":
                        raise
                    errors += 1
                    latency.append((time.perf_counter() - starts[job.job_id]) * 1000)
                    results[job.submission_id] = exc.code
            await runner.join()
    finally:
        await runner.close()
    return Sample(time.perf_counter() - began, latency, errors, reviews, stable_hash(results))


async def experiment(repeats: int) -> dict[str, object]:
    with Path("configs/lab3.toml").open("rb") as handle:
        limits = Limits.model_validate(tomllib.load(handle))
    items = inputs()
    c, b = limits.concurrency_limit, limits.batch_size
    cases = [
        Case("model-stub", "thread", 1, b, 40),
        Case("model-stub", "thread", c, b, 40),
        *(Case("model-stub", "async", c, size, 40) for size in sorted({1, c, b, len(items)})),
        Case("requirements", "thread", c, b),
        Case("requirements", "process", 1, b),
        Case("requirements", "process", c, b),
        Case("model-stub", "process", 1, b),
        Case("model-stub", "process", c, b),
    ]
    rows = []
    for case in cases:
        samples = [await measure(items, case, limits) for _ in range(repeats)]
        wall = statistics.median(s.wall_s for s in samples)
        times = sorted(ms for s in samples for ms in s.latency_ms)
        rows.append(
            asdict(case)
            | {
                "wall_s": round(wall, 4),
                "jobs_per_s": round(
                    statistics.median((len(items) - s.errors) / s.wall_s for s in samples), 2
                ),
                "p50_ms": round(statistics.median(times), 2),
                "p95_ms": round(times[math.ceil(0.95 * len(times)) - 1], 2),
                "errors": sum(s.errors for s in samples),
                "review_required": samples[-1].review_required,
                "output_hashes": sorted({s.output_hash for s in samples}),
                "wall_samples_s": [round(s.wall_s, 4) for s in samples],
            }
        )
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "repeats": repeats,
        "jobs_per_repeat": len(items),
        "submission_ids": [i.submission.submission_id for i in items],
        "limits": limits.model_dump(),
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("reports/lab3_bench.json"))
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats должен быть положительным")
    result = asyncio.run(experiment(args.repeats))
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
