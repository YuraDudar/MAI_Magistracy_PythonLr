"""Запуск синхронного анализатора в отдельном процессе через JSON."""

import asyncio
import sys
from contextlib import suppress

from pydantic import ValidationError

from school_lab.app import build_registry
from school_lab.contracts import validate_report
from school_lab.errors import AnalysisFailure
from school_lab.jobs import AnalysisInput
from school_lab.models import AnalysisReport, DomainModel


class WorkerReply(DomainModel):
    report: AnalysisReport | None = None
    error_code: str | None = None


def analyze(request: AnalysisInput) -> AnalysisReport:
    analyzer = build_registry(request.context.config).create(request.analyzer_id)
    if analyzer.analyzer_version != request.analyzer_version:
        raise AnalysisFailure("version_mismatch", "Версия анализатора изменилась")
    return checked_report(request, analyzer.analyze(request.submission, request.context))


def checked_report(request: AnalysisInput, result: object) -> AnalysisReport:
    report = validate_report(result, request.submission, request.context)
    if (report.analyzer_id, report.analyzer_version) != (request.analyzer_id, request.analyzer_version):
        raise AnalysisFailure("invalid_report", "Отчёт другого анализатора")
    return report


async def run_process(request: AnalysisInput) -> AnalysisReport:
    """Отмена и тайм-аут завершают процесс до освобождения слота."""
    spawn = asyncio.create_task(
        asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "school_lab.job_worker",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
    )
    try:
        process = await asyncio.shield(spawn)
    except asyncio.CancelledError:
        process = await spawn
        with suppress(ProcessLookupError):
            process.kill()
        await process.communicate()
        raise
    except OSError as exc:
        raise AnalysisFailure("adapter_unavailable", "Не удалось запустить процесс анализатора") from exc
    exchange = asyncio.create_task(process.communicate(request.model_dump_json().encode()))
    try:
        output, _ = await asyncio.shield(exchange)
    except asyncio.CancelledError:
        with suppress(ProcessLookupError):
            process.kill()
        await exchange
        raise
    if process.returncode != 0:
        raise AnalysisFailure("adapter_unavailable", "Процесс анализатора недоступен")
    try:
        reply = WorkerReply.model_validate_json(output)
    except ValidationError as exc:
        raise AnalysisFailure("invalid_model_output", "Ответ процесса не читается") from exc
    if reply.report is None:
        raise AnalysisFailure(reply.error_code or "invalid_model_output", "Анализ завершился ошибкой")
    return reply.report


def main() -> None:
    try:
        reply = WorkerReply(report=analyze(AnalysisInput.model_validate_json(sys.stdin.buffer.read())))
    except AnalysisFailure as exc:
        reply = WorkerReply(error_code=exc.code)
    except TimeoutError:
        reply = WorkerReply(error_code="timeout")
    except ConnectionError:
        reply = WorkerReply(error_code="adapter_unavailable")
    except Exception:
        reply = WorkerReply(error_code="adapter_error")
    sys.stdout.buffer.write(reply.model_dump_json().encode())


if __name__ == "__main__":
    main()
