"""Признаки пары и классификатор: схема признаков, невалидный выход модели."""

import math
from typing import Any

import pytest
from conftest import lab2_features

from school_lab.errors import AnalysisFailure, ConfigError
from school_lab.pair_model import FEATURE_NAMES, ReviewClassifier, pair_vector, validate_probabilities
from school_lab.similarity import TfidfCosine


@pytest.fixture(scope="module")
def corpus() -> tuple[dict[str, Any], TfidfCosine]:
    tune = lab2_features("tune")
    features = {f.submission_id: f for f in tune + lab2_features("eval")}
    return features, TfidfCosine(tune)


def test_exact_copy_vector(corpus: tuple[dict[str, Any], TfidfCosine]) -> None:
    features, tfidf = corpus
    vector = pair_vector(features["sub-001"], features["sub-002"], tfidf)
    assert vector is not None and len(vector) == len(FEATURE_NAMES)
    assert vector == pytest.approx((1.0, 1.0, 1.0, 1.0, 0.0))


def test_vector_bounds_and_syntax_flag(corpus: tuple[dict[str, Any], TfidfCosine]) -> None:
    features, tfidf = corpus
    vector = pair_vector(features["sub-008"], features["sub-010"], tfidf)
    assert vector is not None and all(0 <= v <= 1 for v in vector) and vector[-1] == 1.0


@pytest.mark.parametrize("other", ["sub-009", "sub-309", "sub-310"])
def test_no_vector_without_features(corpus: tuple[dict[str, Any], TfidfCosine], other: str) -> None:
    features, tfidf = corpus
    left = "sub-001" if other == "sub-009" else "sub-301"
    assert pair_vector(features[left], features[other], tfidf) is None


@pytest.mark.parametrize(
    "raw",
    [
        [[0.5, 0.5]],  # не та длина
        [[0.5, 0.5], [0.0, 1.5]],
        [[0.5, 0.5], [1.0, -0.1]],
        [[0.5, 0.5], [0.0, math.nan]],
        [[0.5, 0.5], [0.0, "x"]],
        [0.5, 0.5],  # одномерный ответ
        None,
    ],
)
def test_invalid_model_output(raw: Any) -> None:
    with pytest.raises(AnalysisFailure) as error:
        validate_probabilities(raw, 2)
    assert error.value.code == "invalid_model_output"


class FakeModel:
    """Модель с заданным ответом: проверка, что выход не используется без проверки."""

    def __init__(self, answer: Any) -> None:
        self.answer = answer

    def fit(self, rows: Any, labels: Any) -> None:
        pass

    def predict_proba(self, rows: Any) -> Any:
        return self.answer


def test_classifier_rejects_invalid_output() -> None:
    classifier = ReviewClassifier(seed=1, model=FakeModel([[0.1, 2.0]]))
    with pytest.raises(AnalysisFailure):
        classifier.scores([(0.1, 0.2, 0.3, 0.4, 0.0)])


def test_classifier_keeps_unknown_rows() -> None:
    classifier = ReviewClassifier(seed=1, model=FakeModel([[0.3, 0.7], [0.9, 0.1]]))
    assert classifier.scores([(1.0,), None, (0.0,)]) == [0.7, None, 0.1]


def test_classifier_needs_both_classes() -> None:
    with pytest.raises(ConfigError):
        ReviewClassifier(seed=1).fit([(0.1,), (0.2,)], [True, True])


def test_classifier_learns_simple_signal() -> None:
    classifier = ReviewClassifier(seed=1)
    rows = [(v, v, v, 1.0, 0.0) for v in (0.0, 0.1, 0.2, 0.8, 0.9, 1.0)]
    classifier.fit(rows, [False, False, False, True, True, True])
    low, high = classifier.scores([(0.05, 0.05, 0.05, 1.0, 0.0), (0.95, 0.95, 0.95, 1.0, 0.0)])
    assert low is not None and high is not None and low < 0.5 < high
    assert set(classifier.coefficients()) == set(FEATURE_NAMES)
