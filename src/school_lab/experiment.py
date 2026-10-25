"""Эксперимент ЛР 2 на фиксированном учебном корпусе. Порог и модель выбираются только на наборе
настройки, набор оценки используется для итоговых метрик. Корпус учебный: выводы о точности
на реальных студентах из него не следуют."""

import statistics
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from school_lab.config import SimilarityConfig
from school_lab.corpus import (
    LabeledPair,
    Provenance,
    Split,
    check_pairs,
    check_split,
    load_pairs,
    load_provenance,
)
from school_lab.errors import ConfigError
from school_lab.evaluation import (
    Confusion,
    ScoredPair,
    bootstrap_interval,
    choose_threshold,
    evaluate,
    family_folds,
    predict,
    score_pairs,
)
from school_lab.features import CodeFeatures
from school_lab.hashing import stable_hash
from school_lab.models import Assignment
from school_lab.pair_model import FEATURE_NAMES, PAIR_FEATURES_VERSION, ReviewClassifier, pair_vector
from school_lab.pipeline import extract_all, read_submissions
from school_lab.services import RecordError
from school_lab.similarity import SimilarityMethod, SimilarityService, TfidfCosine, TokenJaccard
from school_lab.sources import JSONLSource

SEED = 2026
SPLITS: tuple[Split, ...] = ("tune", "eval")
METRICS: dict[str, Callable[[Confusion], float]] = {
    "precision": lambda c: c.precision,
    "recall": lambda c: c.recall,
    "f1": lambda c: c.f1,
}


@dataclass(frozen=True)
class Corpus:
    """Проверенный корпус: разбиение без утечки семейств, разметка согласована с происхождением."""

    provenance: Provenance
    pairs: dict[Split, list[LabeledPair]]
    features: dict[Split, list[CodeFeatures]]

    def all_features(self) -> list[CodeFeatures]:
        return self.features["tune"] + self.features["eval"]


def load_corpus(data_dir: Path, assignments: Mapping[str, Assignment], config: SimilarityConfig) -> Corpus:
    provenance = load_provenance(data_dir / "provenance.json")
    pairs = load_pairs(data_dir / "pairs.jsonl")
    check_pairs(provenance, pairs)
    features: dict[Split, list[CodeFeatures]] = {}
    for split in SPLITS:
        errors: list[RecordError] = []
        items = list(read_submissions(JSONLSource(data_dir / f"{split}.jsonl"), errors))
        check_split(provenance, split, (submission for _, submission in items))
        features[split] = list(extract_all(items, assignments, config, errors))
        if errors:
            raise ConfigError(f"Ошибки в наборе {split}: {errors[:3]}")
    by_split = {split: [p for p in pairs if provenance.split_of(p.left_id) == split] for split in SPLITS}
    return Corpus(provenance, by_split, features)


def _service(
    method: SimilarityMethod,
    config: SimilarityConfig,
    assignments: Mapping[str, Assignment],
    features: Sequence[CodeFeatures],
) -> SimilarityService:
    service = SimilarityService(method, config, assignments)
    service.add_all(features)
    return service


def _method_block(
    tune: Sequence[ScoredPair], evaluation: Sequence[ScoredPair], threshold: float, rounds: int, seed: int
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    labels = [p.label for p in evaluation]
    scores = [p.score for p in evaluation]
    predicted = predict(scores, threshold)
    block = {
        "threshold": threshold,
        "tune": evaluate([p.score for p in tune], [p.label for p in tune], threshold),
        "eval": evaluate(scores, labels, threshold),
        "eval_ci95": {
            name: bootstrap_interval(predicted, labels, metric, rounds=rounds, seed=seed)
            for name, metric in METRICS.items()
        },
    }
    rows = [
        {
            "left_id": p.left_id,
            "right_id": p.right_id,
            "label": p.label,
            "template_only": p.template_only,
            "score": None if p.score is None else round(p.score, 4),
            "review_required": flag,
        }
        for p, flag in zip(evaluation, predicted, strict=True)
    ]
    return block, rows


def _with_scores(pairs: Sequence[LabeledPair], scores: Sequence[float | None]) -> list[ScoredPair]:
    return [
        ScoredPair(p.left_id, p.right_id, p.derivation_relation, p.template_only, s)
        for p, s in zip(pairs, scores, strict=True)
    ]


def _classifier_scores(
    tune: Sequence[LabeledPair],
    evaluation: Sequence[LabeledPair],
    features: Mapping[str, CodeFeatures],
    tfidf: TfidfCosine,
    seed: int,
) -> tuple[ReviewClassifier, list[float | None], list[float | None]]:
    def rows(pairs: Sequence[LabeledPair]) -> list[tuple[float, ...] | None]:
        return [pair_vector(features[p.left_id], features[p.right_id], tfidf) for p in pairs]

    tune_rows, eval_rows = rows(tune), rows(evaluation)
    known = [(row, p.derivation_relation) for row, p in zip(tune_rows, tune, strict=True) if row is not None]
    classifier = ReviewClassifier(seed)
    classifier.fit([row for row, _ in known], [label for _, label in known])
    return classifier, classifier.scores(tune_rows), classifier.scores(eval_rows)


def _errors(
    method: str,
    rows: Sequence[dict[str, Any]],
    provenance: Provenance,
    explain: SimilarityService,
) -> list[dict[str, Any]]:
    """Ошибки на наборе оценки: ложные сигналы, пропуски и неопределённые положительные пары."""
    result = []
    for row in rows:
        if row["review_required"] == row["label"]:
            continue
        kind = (
            "false_positive"
            if row["review_required"]
            else "uncertain"
            if row["score"] is None
            else "false_negative"
        )
        pair = explain.compare(row["left_id"], row["right_id"])
        result.append(
            {
                "method": method,
                "kind": kind,
                **{k: row[k] for k in ("left_id", "right_id", "score", "template_only")},
                "left_variant": provenance.record(row["left_id"]).variant,
                "right_variant": provenance.record(row["right_id"]).variant,
                "shared_ngrams": pair.shared_ngrams,
                "explanation": pair.explanation,
            }
        )
    return result


def _mean_template_score(rows: Sequence[dict[str, Any]]) -> float:
    scores = [r["score"] for r in rows if r["template_only"] and r["score"] is not None]
    return round(statistics.mean(scores), 4) if scores else 0.0


def _cross_split_max(service: SimilarityService, corpus: Corpus) -> dict[str, Any]:
    """Контроль утечки: максимальное сходство между сдачами настройки и оценки одного задания."""
    tune = {f.submission_id: f.assignment_id for f in corpus.features["tune"]}
    best: dict[str, Any] = {"score": 0.0, "pair": None}
    for item in corpus.features["eval"]:
        for other, assignment in tune.items():
            if assignment == item.assignment_id:
                score = service.compare(item.submission_id, other).score
                if score is not None and score > best["score"]:
                    best = {"score": round(score, 4), "pair": [other, item.submission_id]}
    return best


def grouped_cv(
    corpus: Corpus,
    config: SimilarityConfig,
    assignments: Mapping[str, Assignment],
    folds: int,
    seed: int,
) -> dict[str, Any]:
    """Кросс-валидация по семействам: пара в тесте, только если оба семейства в тестовом фолде,
    в обучении - если оба вне его. Остальные пары фолда отбрасываются. TF-IDF и порог - на обучении."""
    family_of = {r.submission_id: r.family_id for r in corpus.provenance.submissions}
    pairs = corpus.pairs["tune"] + corpus.pairs["eval"]
    positive = {family_of[p.left_id] for p in pairs if p.derivation_relation}
    features = corpus.all_features()
    by_id = {f.submission_id: f for f in features}
    per_fold: list[dict[str, Any]] = []
    for index, test_families in enumerate(family_folds(family_of.values(), positive, folds, seed)):
        sides = [
            (family_of[p.left_id] in test_families, family_of[p.right_id] in test_families) for p in pairs
        ]
        train = [p for p, side in zip(pairs, sides, strict=True) if side == (False, False)]
        test = [p for p, side in zip(pairs, sides, strict=True) if side == (True, True)]
        tfidf = TfidfCosine(f for f in features if family_of[f.submission_id] not in test_families)
        f1: dict[str, float] = {}
        for name, method in (("token_jaccard", TokenJaccard()), ("tfidf_cosine", tfidf)):
            service = _service(method, config, assignments, features)
            train_scored, test_scored = score_pairs(service, train), score_pairs(service, test)
            threshold = round(
                choose_threshold([p.score for p in train_scored], [p.label for p in train_scored]), 4
            )
            f1[name] = evaluate([p.score for p in test_scored], [p.label for p in test_scored], threshold)[
                "f1"
            ]
        _, _, test_scores = _classifier_scores(train, test, by_id, tfidf, seed)
        f1["logreg"] = evaluate(test_scores, [p.derivation_relation for p in test], 0.5)["f1"]
        per_fold.append(
            {
                "fold": index,
                "test_families": sorted(test_families),
                "train_pairs": len(train),
                "test_pairs": len(test),
                "test_positives": sum(p.derivation_relation for p in test),
                "dropped_pairs": len(pairs) - len(train) - len(test),
                "f1": f1,
            }
        )
    summary: dict[str, dict[str, float]] = {}
    for name in ("token_jaccard", "tfidf_cosine", "logreg"):
        values = [fold["f1"][name] for fold in per_fold]
        summary[name] = {
            "mean_f1": round(statistics.mean(values), 4),
            "std_f1": round(statistics.stdev(values), 4) if len(values) > 1 else 0.0,
            "min_f1": min(values),
            "max_f1": max(values),
        }
    return {"folds": folds, "seed": seed, "per_fold": per_fold, "summary": summary}


def run_experiment(
    config: SimilarityConfig,
    assignments: Mapping[str, Assignment],
    data_dir: Path,
    *,
    seed: int = SEED,
    rounds: int = 1000,
    folds: int = 5,
) -> dict[str, Any]:
    """Полный эксперимент. Результат детерминирован при тех же данных, конфигурации и seed."""
    corpus = load_corpus(data_dir, assignments, config)
    features = corpus.all_features()
    by_id = {f.submission_id: f for f in features}
    tfidf = TfidfCosine(corpus.features["tune"])
    services = {
        "token_jaccard": _service(TokenJaccard(), config, assignments, features),
        "tfidf_cosine": _service(tfidf, config, assignments, features),
    }
    methods: dict[str, Any] = {}
    predictions: dict[str, Any] = {}
    errors: list[dict[str, Any]] = []
    for name, service in services.items():
        tune, evaluation = (score_pairs(service, corpus.pairs[split]) for split in SPLITS)
        threshold = round(choose_threshold([p.score for p in tune], [p.label for p in tune]), 4)
        methods[name], predictions[name] = _method_block(tune, evaluation, threshold, rounds, seed)
        errors += _errors(name, predictions[name], corpus.provenance, service)

    classifier, tune_scores, eval_scores = _classifier_scores(
        corpus.pairs["tune"], corpus.pairs["eval"], by_id, tfidf, seed
    )
    block, predictions["logreg"] = _method_block(
        _with_scores(corpus.pairs["tune"], tune_scores),
        _with_scores(corpus.pairs["eval"], eval_scores),
        classifier.decision_threshold,
        rounds,
        seed,
    )
    methods["logreg"] = {
        **block,
        "feature_schema": PAIR_FEATURES_VERSION,
        "features": list(FEATURE_NAMES),
        "coefficients": classifier.coefficients(),
    }
    errors += _errors("logreg", predictions["logreg"], corpus.provenance, services["token_jaccard"])

    # Абляция: шаблон не исключается из признаков. Показывает вклад учёта шаблона.
    no_template = {key: a.model_copy(update={"allowed_template": None}) for key, a in assignments.items()}
    raw_corpus = load_corpus(data_dir, no_template, config)
    raw_service = _service(TokenJaccard(), config, no_template, raw_corpus.all_features())
    raw_tune, raw_eval = (score_pairs(raw_service, raw_corpus.pairs[split]) for split in SPLITS)
    raw_threshold = round(choose_threshold([p.score for p in raw_tune], [p.label for p in raw_tune]), 4)
    raw_block, raw_rows = _method_block(raw_tune, raw_eval, raw_threshold, rounds, seed)
    raw_block["template_only_mean_score"] = _mean_template_score(raw_rows)
    raw_block["template_only_mean_score_excluded"] = _mean_template_score(predictions["token_jaccard"])

    split = {
        name: {
            "families": sorted(corpus.provenance.families_in(name)),
            "submissions": [f.submission_id for f in corpus.features[name]],
            "pairs": len(corpus.pairs[name]),
            "positives": sum(p.derivation_relation for p in corpus.pairs[name]),
            "template_only": sum(p.template_only for p in corpus.pairs[name]),
            "hash": stable_hash(sorted(f.submission_hash for f in corpus.features[name])),
        }
        for name in SPLITS
    }
    return {
        "corpus_version": corpus.provenance.corpus_version,
        "config": {
            "version": config.version,
            "hash": stable_hash(config.model_dump(mode="json")),
            "ngram_size": config.ngram_size,
            "normalize_names": config.normalize_names,
        },
        "seed": seed,
        "bootstrap_rounds": rounds,
        "split": split,
        "leak_check": _cross_split_max(services["token_jaccard"], corpus),
        "tfidf": {
            "fit_size": tfidf.fit_size,
            "vocabulary_size": tfidf.vocabulary_size,
            "fingerprint": tfidf.fingerprint,
        },
        "methods": methods,
        "ablation_no_template": raw_block,
        "grouped_cv": grouped_cv(corpus, config, assignments, folds, seed),
        "errors": errors,
        "predictions": predictions,
    }


def _flat(prefix: str, values: Mapping[str, Any]) -> dict[str, float]:
    return {f"{prefix}{key}": float(value) for key, value in values.items() if isinstance(value, int | float)}


def log_to_mlflow(
    result: Mapping[str, Any],
    tracking_uri: str,
    experiment: str = "lab2-similarity",
    artifact_location: str | None = None,
) -> list[str]:
    """Один run на метод и один на grouped CV. Параметры, метрики и разбиение - артефакты run."""
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, artifact_location=artifact_location)
    mlflow.set_experiment(experiment)
    common = {
        "corpus_version": result["corpus_version"],
        "config_version": result["config"]["version"],
        "config_hash": result["config"]["hash"],
        "ngram_size": result["config"]["ngram_size"],
        "normalize_names": result["config"]["normalize_names"],
        "seed": result["seed"],
        "tune_hash": result["split"]["tune"]["hash"],
        "eval_hash": result["split"]["eval"]["hash"],
    }
    run_ids = []
    for name, block in result["methods"].items():
        with mlflow.start_run(run_name=name) as run:
            params = {**common, "method": name, "threshold": block["threshold"]}
            if name == "tfidf_cosine":
                params |= {f"tfidf_{k}": v for k, v in result["tfidf"].items()}
            if name == "logreg":
                params |= {"feature_schema": block["feature_schema"], "features": ",".join(block["features"])}
            mlflow.log_params(params)
            metrics = _flat("eval_", block["eval"]) | _flat("tune_", block["tune"])
            for metric, (low, high) in block["eval_ci95"].items():
                metrics |= {f"eval_{metric}_ci_low": low, f"eval_{metric}_ci_high": high}
            mlflow.log_metrics(metrics)
            mlflow.log_dict(result["split"], "split.json")
            mlflow.log_dict({"rows": result["predictions"][name]}, "predictions.json")
            mlflow.log_dict({"rows": [e for e in result["errors"] if e["method"] == name]}, "errors.json")
            run_ids.append(run.info.run_id)
    with mlflow.start_run(run_name="grouped-cv") as run:
        cv = result["grouped_cv"]
        mlflow.log_params({**common, "folds": cv["folds"]})
        mlflow.log_metrics({f"{name}_{k}": v for name, s in cv["summary"].items() for k, v in s.items()})
        mlflow.log_dict(cv, "grouped_cv.json")
        run_ids.append(run.info.run_id)
    return run_ids
