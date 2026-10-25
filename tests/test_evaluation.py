"""Метрики, выбор порога, бутстреп и разбиение семейств на фолды."""

import pytest

from school_lab.errors import ConfigError
from school_lab.evaluation import (
    Confusion,
    bootstrap_interval,
    choose_threshold,
    confusion,
    evaluate,
    family_folds,
    predict,
)


def test_confusion_and_metrics() -> None:
    matrix = confusion([True, True, False, False, True], [True, False, True, False, True])
    assert matrix == Confusion(tp=2, fp=1, fn=1, tn=1)
    assert matrix.precision == pytest.approx(2 / 3) and matrix.recall == pytest.approx(2 / 3)
    assert matrix.f1 == pytest.approx(2 / 3)


def test_undefined_metrics_are_zero() -> None:
    matrix = Confusion(tp=0, fp=0, fn=3, tn=5)
    assert (matrix.precision, matrix.recall, matrix.f1) == (0.0, 0.0, 0.0)


def test_uncertain_never_flagged() -> None:
    assert predict([None, 0.9, 0.1], 0.5) == [False, True, False]
    result = evaluate([None, 0.9, None], [True, True, False], 0.5)
    assert result["uncertain"] == 2 and result["uncertain_positives"] == 1
    assert result["uncertain_share"] == pytest.approx(0.6667, abs=1e-4)
    assert result["tp"] + result["fp"] + result["fn"] + result["tn"] == result["pairs"]


def test_threshold_between_classes() -> None:
    threshold = choose_threshold([0.1, 0.2, 0.8, 0.9, None], [False, False, True, True, True])
    assert threshold == pytest.approx(0.5)


def test_threshold_tie_prefers_recall() -> None:
    # Порог 0.45 и 0.65 дают одинаковый F1; выбирается меньший.
    scores = [0.3, 0.6, 0.7, 0.9]
    labels = [False, True, False, True]
    assert choose_threshold(scores, labels) == pytest.approx(0.45)


def test_threshold_needs_positive() -> None:
    with pytest.raises(ConfigError):
        choose_threshold([0.1, None], [False, True])


def test_bootstrap_deterministic_and_bounded() -> None:
    predicted = [True, True, False, False, True, False, True, False]
    labels = [True, False, False, True, True, False, True, False]
    first = bootstrap_interval(predicted, labels, lambda c: c.f1, rounds=200, seed=7)
    assert first == bootstrap_interval(predicted, labels, lambda c: c.f1, rounds=200, seed=7)
    assert 0 <= first[0] <= confusion(predicted, labels).f1 <= first[1] <= 1


def test_family_folds_partition() -> None:
    families = [f"f{i}" for i in range(11)]
    positive = {"f1", "f4", "f7"}
    folds = family_folds(families * 2, positive, 3, seed=1)
    assert sorted(f for fold in folds for f in fold) == sorted(families)
    assert all(len(fold & positive) == 1 for fold in folds)
    assert folds == family_folds(families, positive, 3, seed=1)
