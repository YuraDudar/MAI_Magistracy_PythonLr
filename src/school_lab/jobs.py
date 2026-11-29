"""Состояние попытки анализа и настройки исполнителя."""

from datetime import UTC, datetime
from typing import Literal
from uuid import uuid4

from pydantic import Field

from school_lab.contracts import AnalysisContext
from school_lab.hashing import submission_hash
from school_lab.models import AwareTimestamp, DomainModel, NonEmptyStr, Submission

JobStatus = Literal["pending", "running", "succeeded", "failed", "timed_out", "cancelled"]


def now() -> str:
    return datetime.now(UTC).isoformat()


class Limits(DomainModel):
    concurrency_limit: int = Field(default=3, ge=1)
    queue_limit: int = Field(default=20, ge=0)
    timeout_seconds: float = Field(default=15.0, gt=0)
    batch_size: int = Field(default=6, ge=1)


class AnalysisInput(DomainModel):
    submission: Submission
    context: AnalysisContext
    analyzer_id: NonEmptyStr
    analyzer_version: NonEmptyStr


class AnalysisJob(DomainModel):
    job_id: str = Field(default_factory=lambda: uuid4().hex)
    submission_id: NonEmptyStr
    submission_hash: NonEmptyStr
    analyzer_id: NonEmptyStr
    analyzer_version: NonEmptyStr
    config_hash: NonEmptyStr
    attempt_no: int = Field(default=1, ge=1)
    status: JobStatus = "pending"
    created_at: AwareTimestamp = Field(default_factory=now)
    started_at: AwareTimestamp | None = None
    finished_at: AwareTimestamp | None = None
    error_code: str | None = None
    mlflow_run: str | None = None
    report_id: str | None = None
    cache_hit: bool = False

    @classmethod
    def pending(cls, request: AnalysisInput, attempt_no: int = 1) -> "AnalysisJob":
        return cls(
            submission_id=request.submission.submission_id,
            submission_hash=submission_hash(request.submission),
            analyzer_id=request.analyzer_id,
            analyzer_version=request.analyzer_version,
            config_hash=request.context.config_hash,
            attempt_no=attempt_no,
        )
