"""Сравнение сдач одного задания: методы сходства, результат пары с evidence и top-k кандидатов.
Score - наблюдение для ручного разбора, а не решение о нарушении."""

from collections.abc import Iterable, Mapping
from typing import Literal, Protocol

from pydantic import Field, model_validator
from pydantic_core import PydanticCustomError
from sklearn.feature_extraction.text import TfidfVectorizer

from school_lab.config import SimilarityConfig
from school_lab.errors import AnalysisFailure, ConfigError
from school_lab.features import CodeFeatures, Span
from school_lab.hashing import stable_hash
from school_lab.models import Assignment, DomainModel, Evidence, NonEmptyStr

Status = Literal["scored", "insufficient_data", "invalid_code"]


class SimilarityMethod(Protocol):
    """Метод сходства двух наборов признаков. None - оценка не определена."""

    @property
    def method_id(self) -> str: ...
    @property
    def method_version(self) -> str: ...
    @property
    def fingerprint(self) -> str:
        """Отпечаток данных, от которых зависит метод (например, корпус fit)."""
        ...

    def score(self, left: CodeFeatures, right: CodeFeatures) -> float | None: ...


class TokenJaccard:
    """Baseline: размер пересечения множеств n-грамм, делённый на размер объединения."""

    method_id = "token_jaccard"
    method_version = "1.0"
    fingerprint = "no-fit"

    def score(self, left: CodeFeatures, right: CodeFeatures) -> float | None:
        union = left.ngrams.keys() | right.ngrams.keys()
        if not union:
            return None
        return len(left.ngrams.keys() & right.ngrams.keys()) / len(union)


def _ngram_list(features: CodeFeatures) -> list[str]:
    """Документ для TF-IDF: n-грамма повторяется столько раз, сколько встречается."""
    return [key for key, spans in features.ngrams.items() for _ in spans]


class TfidfCosine:
    """TF-IDF по n-граммам и косинус. Fit один раз на наборе настройки; остальное только transform.
    n-граммы, которых нет в словаре настройки, не учитываются."""

    method_id = "tfidf_cosine"
    method_version = "1.0"

    def __init__(self, fit_corpus: Iterable[CodeFeatures]) -> None:
        documents = [item for item in fit_corpus if not item.is_empty]
        if not documents:
            raise ConfigError("Для fit TF-IDF нужна хотя бы одна сдача с непустыми признаками")
        self._vectorizer = TfidfVectorizer(analyzer=_ngram_list, lowercase=False)
        self._vectorizer.fit(documents)
        self.fingerprint = stable_hash(sorted(item.submission_hash for item in documents))
        self.fit_size = len(documents)
        self.vocabulary_size = len(self._vectorizer.vocabulary_)
        self._cache: dict[str, dict[int, float]] = {}

    def vector(self, features: CodeFeatures) -> dict[int, float]:
        """Нормированная строка TF-IDF как словарь индекс -> вес; кешируется по хешу сдачи.
        Для пары коротких векторов словарь быстрее операций scipy.sparse (см. отчёт ЛР 2)."""
        cached = self._cache.get(features.submission_hash)
        if cached is None:
            row = self._vectorizer.transform([features])
            cached = dict(zip(row.indices.tolist(), row.data.tolist(), strict=True))
            self._cache[features.submission_hash] = cached
        return cached

    def score(self, left: CodeFeatures, right: CodeFeatures) -> float | None:
        small, large = self.vector(left), self.vector(right)
        if not small or not large:
            return None
        if len(small) > len(large):
            small, large = large, small
        return min(1.0, max(0.0, sum(weight * large.get(index, 0.0) for index, weight in small.items())))


class PairResult(DomainModel):
    """Результат сравнения пары. evidence - общие фрагменты в обеих сдачах,
    template_evidence - строки разрешённого шаблона, исключённые из score."""

    method_id: NonEmptyStr
    method_version: NonEmptyStr
    config_hash: NonEmptyStr
    assignment_id: NonEmptyStr
    left_id: NonEmptyStr
    right_id: NonEmptyStr
    left_hash: NonEmptyStr
    right_hash: NonEmptyStr
    same_student: bool
    status: Status
    score: float | None = Field(ge=0, le=1)
    shared_ngrams: int = Field(ge=0)
    evidence: tuple[Evidence, ...]
    template_evidence: tuple[Evidence, ...]
    explanation: NonEmptyStr
    review_required: bool

    @model_validator(mode="after")
    def _consistent(self) -> "PairResult":
        if (self.status == "scored") != (self.score is not None):
            raise PydanticCustomError("pair_status", "score задан только для status=scored")
        if self.review_required and (self.status != "scored" or self.same_student):
            raise PydanticCustomError(
                "pair_status", "review_required только для оценённой пары разных студентов"
            )
        return self


class CandidateList(DomainModel):
    """Top-k по одной сдаче: кандидаты других студентов, свои версии и пары без оценки отдельно."""

    submission_id: NonEmptyStr
    assignment_id: NonEmptyStr
    method_id: NonEmptyStr
    k: int = Field(ge=1)
    compared: int = Field(ge=0)
    candidates: tuple[PairResult, ...]
    own_versions: tuple[PairResult, ...]
    unscored: tuple[str, ...]


def merge_spans(spans: Iterable[Span]) -> list[Span]:
    """Объединяет пересекающиеся и соседние диапазоны строк."""
    merged: list[Span] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _evidence(submission_id: str, spans: Iterable[Span]) -> tuple[Evidence, ...]:
    return tuple(
        Evidence(submission_id=submission_id, field="code", start_line=start, end_line=end)
        for start, end in merge_spans(spans)
    )


class SimilarityService:
    """Индекс признаков по заданиям и сравнение внутри задания полным перебором.
    Индекс хранит n-граммы всех сдач: память растёт линейно с корпусом."""

    def __init__(
        self, method: SimilarityMethod, config: SimilarityConfig, assignments: Mapping[str, Assignment]
    ) -> None:
        self.method = method
        self.config = config
        self.assignments = assignments
        thresholds = config.thresholds.model_dump()
        if method.method_id not in thresholds:
            raise ConfigError(f"Нет порога для метода {method.method_id}")
        self.threshold: float = thresholds[method.method_id]
        self._by_assignment: dict[str, dict[str, CodeFeatures]] = {}
        self._by_id: dict[str, CodeFeatures] = {}

    def add(self, features: CodeFeatures) -> None:
        if features.submission_id in self._by_id:
            raise AnalysisFailure("duplicate_submission", f"{features.submission_id} уже в индексе")
        self._by_id[features.submission_id] = features
        self._by_assignment.setdefault(features.assignment_id, {})[features.submission_id] = features

    def add_all(self, items: Iterable[CodeFeatures]) -> int:
        count = 0
        for features in items:
            self.add(features)
            count += 1
        return count

    def get(self, submission_id: str) -> CodeFeatures:
        try:
            return self._by_id[submission_id]
        except KeyError:
            raise AnalysisFailure("not_found", f"Сдача {submission_id} не проиндексирована") from None

    def ids(self, assignment_id: str | None = None) -> list[str]:
        if assignment_id is None:
            return list(self._by_id)
        return list(self._by_assignment.get(assignment_id, {}))

    def config_hash(self, assignment_id: str) -> str:
        """Конфигурация, шаблон задания и метод вместе с данными fit."""
        assignment = self.assignments.get(assignment_id)
        return stable_hash(
            {
                "config": self.config.model_dump(mode="json"),
                "template": assignment.allowed_template if assignment else None,
                "method": [self.method.method_id, self.method.method_version, self.method.fingerprint],
            }
        )

    def _score(self, left: CodeFeatures, right: CodeFeatures) -> tuple[Status, float | None]:
        if left.error or right.error:
            return "invalid_code", None
        if left.is_empty or right.is_empty:
            return "insufficient_data", None
        score = self.method.score(left, right)
        return ("scored", score) if score is not None else ("insufficient_data", None)

    def _pair(self, left: CodeFeatures, right: CodeFeatures) -> tuple[CodeFeatures, CodeFeatures]:
        if left.submission_id == right.submission_id:
            raise AnalysisFailure("self_match", "Сдача не сравнивается сама с собой")
        if left.assignment_id != right.assignment_id:
            raise AnalysisFailure("assignment_mismatch", "Сравниваются только сдачи одного задания")
        return left, right

    def compare(self, left_id: str, right_id: str) -> PairResult:
        left, right = self._pair(self.get(left_id), self.get(right_id))
        status, score = self._score(left, right)
        return self._result(left, right, status, score)

    def top_k(self, submission_id: str, k: int = 5) -> CandidateList:
        """Полный перебор сдач того же задания. Объекты результата строятся только для выдачи."""
        if k < 1:
            raise AnalysisFailure("invalid_k", "k должно быть не меньше 1")
        query = self.get(submission_id)
        scored: list[tuple[float, str]] = []
        own: list[str] = []
        unscored: list[str] = []
        others = [
            item for key, item in self._by_assignment[query.assignment_id].items() if key != submission_id
        ]
        for other in others:
            if other.student_id == query.student_id:
                own.append(other.submission_id)
                continue
            status, score = self._score(query, other)
            if score is None:
                unscored.append(other.submission_id)
            else:
                scored.append((score, other.submission_id))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return CandidateList(
            submission_id=submission_id,
            assignment_id=query.assignment_id,
            method_id=self.method.method_id,
            k=k,
            compared=len(others),
            candidates=tuple(self.compare(submission_id, other_id) for _, other_id in scored[:k]),
            own_versions=tuple(self.compare(submission_id, other_id) for other_id in sorted(own)),
            unscored=tuple(sorted(unscored)),
        )

    def _result(
        self, left: CodeFeatures, right: CodeFeatures, status: Status, score: float | None
    ) -> PairResult:
        same_student = left.student_id == right.student_id
        shared = left.ngrams.keys() & right.ngrams.keys() if status == "scored" else set()
        evidence = _evidence(left.submission_id, (s for key in shared for s in left.ngrams[key])) + _evidence(
            right.submission_id, (s for key in shared for s in right.ngrams[key])
        )
        template_evidence = _evidence(left.submission_id, ((n, n) for n in left.template_lines)) + _evidence(
            right.submission_id, ((n, n) for n in right.template_lines)
        )
        review = status == "scored" and not same_student and score is not None and score >= self.threshold
        return PairResult(
            method_id=self.method.method_id,
            method_version=self.method.method_version,
            config_hash=self.config_hash(left.assignment_id),
            assignment_id=left.assignment_id,
            left_id=left.submission_id,
            right_id=right.submission_id,
            left_hash=left.submission_hash,
            right_hash=right.submission_hash,
            same_student=same_student,
            status=status,
            score=score,
            shared_ngrams=len(shared),
            evidence=evidence,
            template_evidence=template_evidence,
            explanation=self._explain(left, right, status, score, len(shared), review, same_student),
            review_required=review,
        )

    def _explain(
        self,
        left: CodeFeatures,
        right: CodeFeatures,
        status: Status,
        score: float | None,
        shared: int,
        review: bool,
        same_student: bool,
    ) -> str:
        parts: list[str] = []
        if status == "scored":
            parts.append(
                f"{self.method.method_id} = {score:.3f}, общих {self.config.ngram_size}-грамм: {shared}."
            )
        elif status == "invalid_code":
            parts.append("Сходство не вычислено: код не удалось разобрать на токены.")
        else:
            parts.append(
                "Недостаточно данных: после исключения шаблона и служебных токенов сравнивать нечего."
            )
        for item in (left, right):
            if item.error:
                parts.append(f"{item.submission_id}: {item.error}.")
            elif item.syntax_error:
                parts.append(f"{item.submission_id}: {item.syntax_error}; сравнение выполнено по токенам.")
        if left.template_lines or right.template_lines:
            parts.append(
                f"Строки разрешённого шаблона ({len(left.template_lines)} и {len(right.template_lines)}) "
                "исключены из сравнения."
            )
        if same_student:
            parts.append("Обе сдачи принадлежат одному студенту: это его версии, сигнал не выставляется.")
        elif review:
            parts.append(
                f"Score не ниже порога {self.threshold}: нужен ручной разбор. Это не вывод о нарушении."
            )
        return " ".join(parts)
