"""ML-вариант: признаки пары и простой классификатор сигнала ручного разбора.
Вероятность модели - недоверенный выход: проверяется до использования."""

import math
from collections.abc import Sequence
from typing import Any

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from school_lab.errors import AnalysisFailure, ConfigError
from school_lab.features import CodeFeatures
from school_lab.similarity import TfidfCosine, TokenJaccard

PAIR_FEATURES_VERSION = "pair-features-v1"
FEATURE_NAMES = ("token_jaccard", "tfidf_cosine", "containment", "size_ratio", "syntax_issue")

Row = tuple[float, ...]


def pair_vector(left: CodeFeatures, right: CodeFeatures, tfidf: TfidfCosine) -> Row | None:
    """Признаки пары по схеме pair-features-v1. None - сравнивать нечего (как и у baseline).
    containment ловит частичное копирование: доля общих n-грамм от меньшей сдачи."""
    if left.error or right.error or left.is_empty or right.is_empty:
        return None
    left_keys, right_keys = left.ngrams.keys(), right.ngrams.keys()
    shared = len(left_keys & right_keys)
    smaller, larger = sorted((len(left_keys), len(right_keys)))
    return (
        TokenJaccard().score(left, right) or 0.0,
        tfidf.score(left, right) or 0.0,
        shared / smaller,
        smaller / larger,
        float(bool(left.syntax_error or right.syntax_error)),
    )


def validate_probabilities(raw: Any, expected: int) -> list[float]:
    """Ответ predict_proba: ровно expected строк, вероятность класса 1 конечна и лежит в [0, 1]."""
    try:
        values = [float(row[1]) for row in raw]
    except (TypeError, ValueError, IndexError) as exc:
        raise AnalysisFailure("invalid_model_output", f"Выход модели не числовой: {exc}") from exc
    if len(values) != expected:
        raise AnalysisFailure(
            "invalid_model_output", f"Ожидалось {expected} вероятностей, получено {len(values)}"
        )
    if any(not math.isfinite(v) or not 0 <= v <= 1 for v in values):
        raise AnalysisFailure("invalid_model_output", "Вероятность вне [0, 1] или не число")
    return values


class ReviewClassifier:
    """Логистическая регрессия со стандартизацией и балансом классов.
    Порог решения фиксирован (0.5), чтобы не подбирать его на тех же данных, что и веса."""

    def __init__(self, seed: int, model: Any = None, decision_threshold: float = 0.5) -> None:
        self.model = model or make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", random_state=seed)
        )
        self.decision_threshold = decision_threshold

    def fit(self, rows: Sequence[Row], labels: Sequence[bool]) -> None:
        if len(set(labels)) < 2:
            raise ConfigError("Для обучения нужны пары обоих классов")
        self.model.fit([list(row) for row in rows], [int(label) for label in labels])

    def scores(self, rows: Sequence[Row | None]) -> list[float | None]:
        """Вероятность положительного класса; для пар без признаков - None."""
        known = [row for row in rows if row is not None]
        probabilities: list[float] = []
        if known:
            raw = self.model.predict_proba([list(row) for row in known])
            probabilities = validate_probabilities(raw, len(known))
        values = iter(probabilities)
        return [None if row is None else next(values) for row in rows]

    def coefficients(self) -> dict[str, float]:
        weights = self.model[-1].coef_[0]
        return {name: round(float(w), 4) for name, w in zip(FEATURE_NAMES, weights, strict=True)}
