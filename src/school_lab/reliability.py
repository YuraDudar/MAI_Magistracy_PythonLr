"""Повторы модели и передача проблемной сдачи на ручной разбор."""

import ast
import asyncio
import json
import logging
import random
from collections.abc import Awaitable, Callable
from time import perf_counter

from pydantic import Field

from school_lab.config import MLConfig
from school_lab.contracts import make_report
from school_lab.errors import AnalysisFailure
from school_lab.job_store import JobStore
from school_lab.job_worker import checked_report
from school_lab.jobs import AnalysisInput, AnalysisJob
from school_lab.models import AnalysisReport, DomainModel, Finding
from school_lab.preparation import FEATURE_SCHEMAS

Adapter = Callable[[AnalysisInput], Awaitable[AnalysisReport]]
TRANSIENT = {"adapter_unavailable", "timeout"}
ERRORS = TRANSIENT | {
    "invalid_code",
    "invalid_model_output",
    "invalid_report",
    "unsupported_schema_version",
    "input_too_long",
    "version_mismatch",
    "adapter_error",
    "budget_exhausted",
}


class RetryPolicy(DomainModel):
    max_attempts: int = Field(default=3, ge=1, le=10)
    backoff_seconds: float = Field(default=0.05, ge=0, le=5)
    call_timeout: float = Field(default=2, gt=0)
    max_chars: int = Field(default=50000, ge=1)
    call_budget: int = Field(default=1000, ge=1)


def check_input(request: AnalysisInput, limit: int) -> None:
    submission = request.submission
    if len(submission.text) + len(submission.code) > limit:
        raise AnalysisFailure("input_too_long", "Превышен размер входа")
    config = request.context.config
    if isinstance(config, MLConfig) and config.feature_schema_version not in FEATURE_SCHEMAS:
        raise AnalysisFailure("unsupported_schema_version", "Несовместимая схема признаков")
    try:
        ast.parse(submission.code)
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise AnalysisFailure("invalid_code", "Некорректный код") from exc


async def reliable_analysis(
    job: AnalysisJob,
    request: AnalysisInput,
    adapter: Adapter,
    store: JobStore,
    policy: RetryPolicy,
    jitter: Callable[[], float] = random.random,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> AnalysisReport:
    """Бюджет учитывает вызов до обращения к адаптеру."""
    for number in range(1, policy.max_attempts + 1):
        start = perf_counter()
        error = ""
        try:
            check_input(request, policy.max_chars)
            store.charge(job, number, policy.call_budget)
            async with asyncio.timeout(policy.call_timeout):
                return checked_report(request, await adapter(request))
        except TimeoutError:
            error = "timeout"
        except (ConnectionError, OSError):
            error = "adapter_unavailable"
        except AnalysisFailure as exc:
            error = exc.code if exc.code in ERRORS else "adapter_error"
        except asyncio.CancelledError:
            error = "cancelled"
            raise
        except Exception:
            error = "adapter_error"
        finally:
            event: dict[str, object] = dict(
                correlation_id=job.job_id,
                job_id=job.job_id,
                attempt_no=number,
                status="failed" if error else "succeeded",
                duration_ms=round((perf_counter() - start) * 1000, 3),
                error_code=error or None,
                analyzer_version=request.analyzer_version,
            )
            store.event(job.job_id, number, event)
            logging.getLogger(__name__).info(json.dumps(event))
        if error not in TRANSIENT or number == policy.max_attempts:
            break
        await sleep(policy.backoff_seconds * 2 ** (number - 1) * (1 + jitter()))
    return make_report(
        request.submission,
        request.context,
        analyzer_id="manual-review",
        analyzer_version="1.0",
        findings=(
            Finding(
                kind="processing_error",
                score=None,
                evidence=(),
                explanation=f"{error}: требуется проверка преподавателя",
            ),
        ),
        review_required=True,
    )
