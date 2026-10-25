import copy
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from school_lab.config import LLMConfig, MLConfig, SimilarityConfig, load_config, load_similarity_config
from school_lab.contracts import AnalysisContext
from school_lab.features import CodeFeatures
from school_lab.models import Assignment, Submission
from school_lab.parsing import load_assignments, parse_submission
from school_lab.pipeline import features_from
from school_lab.repositories import InMemorySubmissionRepository
from school_lab.services import RecordError, SubmissionService
from school_lab.similarity import SimilarityService, TfidfCosine, TokenJaccard
from school_lab.sources import JSONLSource

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"


def load_public() -> list[dict[str, Any]]:
    lines = (DATA_DIR / "submissions.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


@pytest.fixture
def public_submissions() -> list[dict[str, Any]]:
    return load_public()


@pytest.fixture
def raw_submission() -> dict[str, Any]:
    """Свежая копия корректной сдачи sub-001 для каждого теста."""
    return copy.deepcopy(load_public()[0])


@pytest.fixture
def changed(raw_submission: dict[str, Any]) -> Callable[..., dict[str, Any]]:
    def make(**updates: Any) -> dict[str, Any]:
        result = copy.deepcopy(raw_submission)
        result.update(updates)
        return result

    return make


@pytest.fixture
def repository() -> InMemorySubmissionRepository:
    return InMemorySubmissionRepository()


@pytest.fixture
def service(repository: InMemorySubmissionRepository) -> SubmissionService:
    return SubmissionService(repository)


@pytest.fixture
def assignments() -> list[Assignment]:
    return load_assignments(DATA_DIR / "assignments.json")


@pytest.fixture(params=["llm", "ml"])
def config(request: pytest.FixtureRequest) -> LLMConfig | MLConfig:
    """Оба режима анализа: тесты с этой фикстурой выполняются дважды."""
    return load_config(CONFIG_DIR / f"{request.param}.toml")


@pytest.fixture
def context(assignments: list[Assignment]) -> AnalysisContext:
    return AnalysisContext(assignment=assignments[0], config=load_config(CONFIG_DIR / "llm.toml"))


@pytest.fixture
def submission(raw_submission: dict[str, Any]) -> Submission:
    return parse_submission(raw_submission)


def make_submission(raw: dict[str, Any], **updates: Any) -> Submission:
    return parse_submission({**copy.deepcopy(raw), **updates})


LAB2_DIR = DATA_DIR / "lab2"


def lab2_features(split: str, config: SimilarityConfig | None = None) -> list[CodeFeatures]:
    """Признаки набора tune/eval учебного корпуса ЛР 2."""
    config = config or load_similarity_config(CONFIG_DIR / "similarity.toml")
    assignments = {a.assignment_id: a for a in load_assignments(DATA_DIR / "assignments.json")}
    errors: list[RecordError] = []
    result = list(features_from(JSONLSource(LAB2_DIR / f"{split}.jsonl"), assignments, config, errors))
    assert errors == []
    return result


@pytest.fixture
def similarity_config() -> SimilarityConfig:
    return load_similarity_config(CONFIG_DIR / "similarity.toml")


@pytest.fixture
def assignment_map(assignments: list[Assignment]) -> dict[str, Assignment]:
    return {a.assignment_id: a for a in assignments}


@pytest.fixture
def token_service(
    similarity_config: SimilarityConfig, assignment_map: dict[str, Assignment]
) -> SimilarityService:
    """Token baseline по всему корпусу ЛР 2."""
    service = SimilarityService(TokenJaccard(), similarity_config, assignment_map)
    service.add_all(lab2_features("tune") + lab2_features("eval"))
    return service


@pytest.fixture
def tfidf_service(
    similarity_config: SimilarityConfig, assignment_map: dict[str, Assignment]
) -> SimilarityService:
    """TF-IDF: fit на наборе настройки, индекс по всему корпусу без повторного fit."""
    service = SimilarityService(TfidfCosine(lab2_features("tune")), similarity_config, assignment_map)
    service.add_all(lab2_features("tune") + lab2_features("eval"))
    return service


@pytest.fixture(params=["token", "tfidf"])
def any_service(
    request: pytest.FixtureRequest, token_service: SimilarityService, tfidf_service: SimilarityService
) -> SimilarityService:
    """Оба метода: тесты с этой фикстурой выполняются дважды."""
    return token_service if request.param == "token" else tfidf_service
