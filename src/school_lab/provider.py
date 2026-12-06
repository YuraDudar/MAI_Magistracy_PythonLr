"""HTTP-провайдер обратной связи по числовым признакам."""

import httpx
from pydantic import ValidationError

from school_lab.config import MLConfig
from school_lab.errors import AnalysisFailure
from school_lab.feedback import ModelFeedback, feedback_report, parse_feedback
from school_lab.jobs import AnalysisInput
from school_lab.models import AnalysisReport, DomainModel
from school_lab.preparation import FeaturePreparer


class ProviderReply(DomainModel):
    artifact_version: str
    feature_schema_version: str
    feedback: ModelFeedback


async def remote_analysis(url: str, request: AnalysisInput) -> AnalysisReport:
    config = request.context.config
    if not isinstance(config, MLConfig):
        raise AnalysisFailure("unsupported_schema_version", "Требуется ML")
    payload = FeaturePreparer(config.feature_schema_version).prepare(
        request.submission, request.context.assignment
    )
    async with httpx.AsyncClient(trust_env=False) as client:
        try:
            response = await client.post(url, json=payload)
        except httpx.TimeoutException as exc:
            raise TimeoutError from exc
        except httpx.TransportError as exc:
            raise ConnectionError from exc
    if response.status_code >= 500 or response.status_code == 429:
        raise ConnectionError
    try:
        response.raise_for_status()
        reply = ProviderReply.model_validate_json(response.content)
    except (ValidationError, httpx.HTTPStatusError) as exc:
        raise AnalysisFailure("invalid_model_output", "Некорректный ответ модели") from exc
    if reply.artifact_version != request.analyzer_version:
        raise AnalysisFailure("version_mismatch", "Устаревший артефакт модели")
    if reply.feature_schema_version != config.feature_schema_version:
        raise AnalysisFailure("unsupported_schema_version", "Несовместимая схема признаков")
    feedback = parse_feedback(reply.feedback, request.context.assignment)
    if any(c.status != "insufficient_evidence" and not c.evidence for c in feedback.criteria):
        raise AnalysisFailure("invalid_model_output", "Для вывода по критерию требуется ссылка на строку")
    return feedback_report(
        request.submission, request.context, request.analyzer_id, request.analyzer_version, feedback
    )
