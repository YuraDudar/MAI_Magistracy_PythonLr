"""Оценка обнаружения учебного отношения derivation_relation: выбор порога, матрица ошибок,
бутстреп-интервалы и разбиение семейств на фолды. Метрики относятся к учебному корпусу."""

import random
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass

from school_lab.corpus import LabeledPair
from school_lab.errors import ConfigError
from school_lab.similarity import SimilarityService


@dataclass(frozen=True, slots=True)
class ScoredPair:
    """Размеченная пара и score метода. score=None - результат неопределён."""

    left_id: str
    right_id: str
    label: bool
    template_only: bool
    score: float | None


def score_pairs(service: SimilarityService, pairs: Iterable[LabeledPair]) -> list[ScoredPair]:
    return [
        ScoredPair(
            pair.left_id,
            pair.right_id,
            pair.derivation_relation,
            pair.template_only,
            service.compare(pair.left_id, pair.right_id).score,
        )
        for pair in pairs
    ]


@dataclass(frozen=True, slots=True)
class Confusion:
    """Матрица ошибок. Неопределённая метрика (деление на ноль) считается 0."""

    tp: int
    fp: int
    fn: int
    tn: int

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0


def predict(scores: Sequence[float | None], threshold: float) -> list[bool]:
    """Сигнал review_required. Неопределённый результат сигнала не даёт и учитывается отдельно."""
    return [score is not None and score >= threshold for score in scores]


def confusion(predicted: Sequence[bool], labels: Sequence[bool]) -> Confusion:
    pairs = list(zip(predicted, labels, strict=True))
    return Confusion(
        tp=sum(p and y for p, y in pairs),
        fp=sum(p and not y for p, y in pairs),
        fn=sum(not p and y for p, y in pairs),
        tn=sum(not p and not y for p, y in pairs),
    )


def choose_threshold(scores: Sequence[float | None], labels: Sequence[bool]) -> float:
    """Порог с максимальным F1 среди середин между соседними score. При равенстве берётся
    меньший порог: пропуск случая для ручного разбора хуже лишней проверки."""
    known = sorted({s for s, y in zip(scores, labels, strict=True) if s is not None})
    if not any(y and s is not None for s, y in zip(scores, labels, strict=True)):
        raise ConfigError("В наборе настройки нет оценённых положительных пар")
    candidates = [known[0]] + [(a + b) / 2 for a, b in zip(known, known[1:], strict=False)]
    return max(candidates, key=lambda t: (confusion(predict(scores, t), labels).f1, -t))


def evaluate(scores: Sequence[float | None], labels: Sequence[bool], threshold: float) -> dict[str, float]:
    matrix = confusion(predict(scores, threshold), labels)
    uncertain = [y for s, y in zip(scores, labels, strict=True) if s is None]
    return {
        "pairs": len(labels),
        "positives": sum(labels),
        "tp": matrix.tp,
        "fp": matrix.fp,
        "fn": matrix.fn,
        "tn": matrix.tn,
        "precision": round(matrix.precision, 4),
        "recall": round(matrix.recall, 4),
        "f1": round(matrix.f1, 4),
        "uncertain": len(uncertain),
        "uncertain_share": round(len(uncertain) / len(labels), 4) if labels else 0.0,
        "uncertain_positives": sum(uncertain),
    }


def bootstrap_interval(
    predicted: Sequence[bool],
    labels: Sequence[bool],
    metric: Callable[[Confusion], float],
    *,
    rounds: int,
    seed: int,
    level: float = 0.95,
) -> tuple[float, float]:
    """Перцентильный интервал по выборкам пар с возвращением. Пары одного семейства зависимы,
    поэтому интервал скорее занижает неопределённость."""
    rng = random.Random(seed)
    size = len(labels)
    values = []
    for _ in range(rounds):
        sample = [rng.randrange(size) for _ in range(size)]
        values.append(metric(confusion([predicted[i] for i in sample], [labels[i] for i in sample])))
    values.sort()
    low = values[int((1 - level) / 2 * (rounds - 1))]
    high = values[int((1 + level) / 2 * (rounds - 1))]
    return round(low, 4), round(high, 4)


def family_folds(families: Iterable[str], positive: set[str], k: int, seed: int) -> list[set[str]]:
    """Семейства по k фолдам целиком. Семейства с производными раскладываются первыми,
    чтобы в каждом фолде были положительные пары."""
    rng = random.Random(seed)
    unique = sorted(set(families))
    with_positive = [f for f in unique if f in positive]
    rest = [f for f in unique if f not in positive]
    rng.shuffle(with_positive)
    rng.shuffle(rest)
    folds: list[set[str]] = [set() for _ in range(k)]
    for index, family in enumerate(with_positive + rest):
        folds[index % k].add(family)
    return folds
