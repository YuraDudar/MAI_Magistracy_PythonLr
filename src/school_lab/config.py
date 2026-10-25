"""Конфигурация режима анализа: LLM хранит версию шаблона запроса, ML - версию схемы признаков."""

import tomllib
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, TypeAdapter, ValidationError

from school_lab.errors import ConfigError
from school_lab.models import DomainModel, NonEmptyStr


class LLMConfig(DomainModel):
    mode: Literal["llm"]
    prompt_template_version: NonEmptyStr


class MLConfig(DomainModel):
    mode: Literal["ml"]
    feature_schema_version: NonEmptyStr


AnalysisConfig = Annotated[LLMConfig | MLConfig, Field(discriminator="mode")]
_CONFIG = TypeAdapter[LLMConfig | MLConfig](AnalysisConfig)


def parse_config(raw: object) -> LLMConfig | MLConfig:
    try:
        return _CONFIG.validate_python(raw)
    except ValidationError as exc:
        raise ConfigError(
            f"Некорректная конфигурация: {exc.errors()[0]['msg']} ({exc.errors()[0]['loc']})"
        ) from exc


def load_config(path: Path) -> LLMConfig | MLConfig:
    try:
        with path.open("rb") as handle:
            raw = tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"Конфигурация {path} не прочитана: {exc}") from exc
    return parse_config(raw)


class Thresholds(DomainModel):
    """Пороги сигнала review_required для каждого метода сходства."""

    token_jaccard: float = Field(ge=0, le=1)
    tfidf_cosine: float = Field(ge=0, le=1)


class SimilarityConfig(DomainModel):
    """Параметры признаков и пороги. Входит в config_hash результата сравнения."""

    version: NonEmptyStr
    ngram_size: int = Field(ge=1, le=10)
    normalize_names: bool
    thresholds: Thresholds


def load_similarity_config(path: Path) -> SimilarityConfig:
    try:
        with path.open("rb") as handle:
            return SimilarityConfig.model_validate(tomllib.load(handle))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"Конфигурация {path} не прочитана: {exc}") from exc
    except ValidationError as exc:
        error = exc.errors()[0]
        raise ConfigError(f"Некорректная конфигурация сходства: {error['msg']} ({error['loc']})") from exc
