"""HTTP-интерфейс локального сервиса анализа."""

import os
import tomllib
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping
from contextlib import asynccontextmanager, contextmanager, nullcontext
from functools import partial
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import TypeAdapter

from school_lab.app import build_registry
from school_lab.config import MLConfig, load_config
from school_lab.contracts import AnalysisContext
from school_lab.decisions import DecisionInput, TeacherDecision
from school_lab.errors import AnalysisFailure
from school_lab.executor import JobExecutor
from school_lab.job_store import JobStore
from school_lab.job_worker import checked_report, run_process
from school_lab.jobs import AnalysisInput, AnalysisJob, Limits
from school_lab.models import AnalysisReport, Assignment, DomainModel, NonEmptyStr, Submission
from school_lab.parsing import load_assignments
from school_lab.provider import remote_analysis
from school_lab.reliability import RetryPolicy, reliable_analysis

Adapter = Callable[[AnalysisInput], Awaitable[AnalysisReport]]


class Principal(DomainModel):
    role: Literal["student", "teacher"]
    subject: NonEmptyStr
    assignments: tuple[str, ...] = ()

    def permits(self, submission: Submission) -> bool:
        if self.role == "student":
            return submission.student_id == self.subject
        return submission.assignment_id in self.assignments


class StartAnalysis(DomainModel):
    analyzer_id: Literal["requirements", "model-stub", "model-http"] = "model-stub"


@contextmanager
def tracking_run(
    path: Path, limits: Limits, config: MLConfig, policy: RetryPolicy | None = None
) -> Iterator[str]:
    """Регистрирует запуск сервиса в локальном MLflow."""
    from mlflow.tracking import MlflowClient

    client = MlflowClient(tracking_uri=f"sqlite:///{(path.parent / 'mlflow.db').resolve().as_posix()}")
    name = "lab4-service" if policy else "lab3-service"
    experiment = client.get_experiment_by_name(name)
    experiment_id = (
        experiment.experiment_id
        if experiment
        else client.create_experiment(name, artifact_location=(path.parent / "artifacts").resolve().as_uri())
    )
    run_id = client.create_run(experiment_id).info.run_id
    try:
        parameters = limits.model_dump() | config.model_dump()
        if policy:
            parameters.update(policy.model_dump())
        for key, value in parameters.items():
            client.log_param(run_id, key, value)
        registry = build_registry(config)
        for name in ("requirements", "model-stub"):
            client.log_param(run_id, name, registry.create(name).analyzer_version)
        yield f"runs:/{run_id}"
    except BaseException:
        client.set_terminated(run_id, "FAILED")
        raise
    else:
        client.set_terminated(run_id)


def build_api(
    path: Path,
    assignments: Mapping[str, Assignment],
    config: MLConfig,
    tokens: Mapping[str, Principal],
    limits: Limits,
    adapter: Adapter = run_process,
    run_id: str | None = None,
    policy: RetryPolicy | None = None,
    provider_url: str = "",
    artifact_version: str = "1.0",
) -> FastAPI:
    registry = build_registry(config)
    bearer = HTTPBearer(auto_error=False)
    store = JobStore(path)
    executor: JobExecutor
    run_uri: str

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        nonlocal run_uri, executor
        tracking = nullcontext(f"runs:/{run_id}") if run_id else tracking_run(path, limits, config, policy)
        with store.single_runner(), tracking as run_uri:
            executor = JobExecutor(limits, store.save)
            store.recover()
            try:
                yield
            finally:
                await executor.close()

    app = FastAPI(title="Анализ учебных сдач", lifespan=lifespan)

    async def principal(auth: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]) -> Principal:
        identity = tokens.get(auth.credentials) if auth else None
        if identity is None:
            raise HTTPException(401, "Требуется токен", headers={"WWW-Authenticate": "Bearer"})
        return identity

    def visible(key: str, who: Principal) -> Submission:
        item = store.submission(key)
        if item is None or not who.permits(item):
            raise HTTPException(404, "Объект не найден")
        return item

    def visible_job(key: str, who: Principal) -> AnalysisJob:
        job = store.job(key)
        if job is None:
            raise HTTPException(404, "Объект не найден")
        visible(job.submission_id, who)
        return job

    @app.exception_handler(AnalysisFailure)
    async def failure(request: Request, exc: AnalysisFailure) -> JSONResponse:
        status = {"conflict": 409, "queue_full": 429, "closed": 503}.get(exc.code, 400)
        return JSONResponse({"code": exc.code}, status_code=status)

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse({"code": "invalid_request"}, status_code=422)

    @app.post("/submissions")
    async def submit(submission: Submission, who: Annotated[Principal, Depends(principal)]) -> dict[str, str]:
        previous = store.submission(submission.submission_id)
        if not who.permits(submission) or (previous and not who.permits(previous)):
            raise HTTPException(404, "Объект не найден")
        if submission.assignment_id not in assignments:
            raise HTTPException(422, "Неизвестное задание")
        return {"status": store.accept(submission), "submission_id": submission.submission_id}

    async def checked(request: AnalysisInput) -> AnalysisReport:
        return checked_report(request, await adapter(request))

    @app.post("/submissions/{submission_id}/analysis", status_code=202)
    async def start(
        submission_id: str,
        body: StartAnalysis,
        who: Annotated[Principal, Depends(principal)],
        idempotency_key: Annotated[str, Header(min_length=1, max_length=200)],
    ) -> AnalysisJob:
        submission = visible(submission_id, who)
        if not idempotency_key.strip():
            raise HTTPException(422, "Требуется ключ запроса")
        context = AnalysisContext(assignment=assignments[submission.assignment_id], config=config)
        version = artifact_version
        selected = adapter
        if body.analyzer_id == "model-http":
            if not provider_url or policy is None:
                raise HTTPException(422, "Провайдер не настроен")
            selected = partial(remote_analysis, provider_url)
        else:
            version = registry.create(body.analyzer_id).analyzer_version
        request = AnalysisInput(
            submission=submission,
            context=context,
            analyzer_id=body.analyzer_id,
            analyzer_version=version,
        )
        job, schedule = store.reserve(
            request, f"{who.role}/{who.subject}", idempotency_key, run_uri, executor.check_capacity
        )
        if schedule:
            if policy is None:
                executor.submit(job, partial(checked, request))
            else:
                executor.submit(job, partial(reliable_analysis, job, request, selected, store, policy))
        return job

    @app.get("/jobs/{job_id}")
    async def status(job_id: str, who: Annotated[Principal, Depends(principal)]) -> AnalysisJob:
        return visible_job(job_id, who)

    @app.get("/submissions/{submission_id}/jobs")
    async def history(submission_id: str, who: Annotated[Principal, Depends(principal)]) -> list[AnalysisJob]:
        visible(submission_id, who)
        return store.history(submission_id)

    @app.post("/jobs/{job_id}/cancel")
    async def cancel(job_id: str, who: Annotated[Principal, Depends(principal)]) -> AnalysisJob:
        visible_job(job_id, who)
        await executor.cancel_and_wait(job_id)
        return visible_job(job_id, who)

    @app.get("/submissions/{submission_id}/reports")
    async def reports(
        submission_id: str, who: Annotated[Principal, Depends(principal)]
    ) -> list[AnalysisReport]:
        visible(submission_id, who)
        return store.reports(submission_id)

    def report_access(report_id: str, who: Principal, teacher: bool = False) -> None:
        item = store.report_submission(report_id)
        if item is None or not who.permits(item) or (teacher and who.role != "teacher"):
            raise HTTPException(404, "Объект не найден")

    @app.post("/reports/{report_id}/decisions", status_code=201)
    async def decide(
        report_id: str, body: DecisionInput, who: Annotated[Principal, Depends(principal)]
    ) -> TeacherDecision:
        report_access(report_id, who, teacher=True)
        decision = TeacherDecision(**body.model_dump(), report_id=report_id, teacher_id=who.subject)
        store.add_decision(decision)
        return decision

    @app.get("/reports/{report_id}/decisions")
    async def decision_history(
        report_id: str, who: Annotated[Principal, Depends(principal)]
    ) -> list[TeacherDecision]:
        report_access(report_id, who, teacher=True)
        return store.decisions(report_id)

    @app.get("/reports/{report_id}/feedback")
    async def feedback(report_id: str, who: Annotated[Principal, Depends(principal)]) -> list[str]:
        report_access(report_id, who)
        return [d.feedback for d in store.decisions(report_id) if d.feedback]

    return app


def create_app() -> FastAPI:
    """Собирает приложение из локальной конфигурации проекта."""
    with Path("configs/lab3.toml").open("rb") as handle:
        limits = Limits.model_validate(tomllib.load(handle))
    raw = Path("out/lab3-access.json").read_bytes()
    tokens = TypeAdapter(dict[str, Principal]).validate_json(raw)
    config = load_config(Path("configs/ml.toml"))
    if not isinstance(config, MLConfig):
        raise ValueError("Сервис ожидает конфигурацию ML")
    return build_api(
        Path("out/lab3.sqlite"),
        {a.assignment_id: a for a in load_assignments(Path("data/assignments.json"))},
        config,
        tokens,
        limits,
    )


def create_release(*, adapter: Adapter = run_process) -> FastAPI:
    """Собирает автономный релиз из TOML и локального каталога состояния."""
    state = Path(os.environ.get("SCHOOL_STATE", "out/lab4"))
    with Path(os.environ.get("SCHOOL_CONFIG", "configs/lab4.toml")).open("rb") as handle:
        raw = tomllib.load(handle)
    tokens = TypeAdapter(dict[str, Principal]).validate_json((state / "access.json").read_bytes())
    config = load_config(Path("configs/ml.toml"))
    if not isinstance(config, MLConfig):
        raise ValueError("Требуется ML")
    return build_api(
        state / "jobs.sqlite",
        {a.assignment_id: a for a in load_assignments(Path("data/assignments.json"))},
        config,
        tokens,
        Limits.model_validate(raw["limits"]),
        adapter=adapter,
        policy=RetryPolicy.model_validate(raw["retry"]),
        provider_url=raw["provider"]["url"],
        artifact_version=raw["provider"]["artifact_version"],
    )
