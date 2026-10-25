"""Эксперимент: порог только по настройке, отсутствие утечки семейств, grouped CV,
воспроизводимость результата и сохранённого в MLflow эксперимента."""

from pathlib import Path
from typing import Any

import pytest
from conftest import LAB2_DIR

from school_lab.config import SimilarityConfig
from school_lab.evaluation import choose_threshold, score_pairs
from school_lab.experiment import load_corpus, log_to_mlflow, run_experiment
from school_lab.models import Assignment
from school_lab.similarity import SimilarityService, TokenJaccard


@pytest.fixture(scope="module")
def experiment() -> dict[str, Any]:
    from conftest import CONFIG_DIR, DATA_DIR

    from school_lab.config import load_similarity_config
    from school_lab.parsing import load_assignments

    config = load_similarity_config(CONFIG_DIR / "similarity.toml")
    assignments = {a.assignment_id: a for a in load_assignments(DATA_DIR / "assignments.json")}
    return run_experiment(config, assignments, LAB2_DIR, rounds=100)


def test_result_is_reproducible(
    experiment: dict[str, Any], similarity_config: SimilarityConfig, assignment_map: dict[str, Assignment]
) -> None:
    assert run_experiment(similarity_config, assignment_map, LAB2_DIR, rounds=100) == experiment


def test_threshold_uses_only_tune(
    experiment: dict[str, Any], similarity_config: SimilarityConfig, assignment_map: dict[str, Assignment]
) -> None:
    corpus = load_corpus(LAB2_DIR, assignment_map, similarity_config)
    service = SimilarityService(TokenJaccard(), similarity_config, assignment_map)
    service.add_all(corpus.features["tune"])  # оценочных сдач в индексе нет вовсе
    tune = score_pairs(service, corpus.pairs["tune"])
    expected = round(choose_threshold([p.score for p in tune], [p.label for p in tune]), 4)
    assert experiment["methods"]["token_jaccard"]["threshold"] == expected


def test_config_thresholds_match_experiment(
    experiment: dict[str, Any], similarity_config: SimilarityConfig
) -> None:
    """Пороги в configs/similarity.toml - те, что выбраны на настройке. Изменился корпус - обновить конфиг."""
    for name, value in similarity_config.thresholds.model_dump().items():
        assert experiment["methods"][name]["threshold"] == value


def test_no_family_leak(experiment: dict[str, Any]) -> None:
    split = experiment["split"]
    assert not set(split["tune"]["families"]) & set(split["eval"]["families"])
    assert not set(split["tune"]["submissions"]) & set(split["eval"]["submissions"])
    assert experiment["leak_check"]["score"] < 0.9  # нет почти копий между наборами


def test_tfidf_fit_on_tune_only(experiment: dict[str, Any]) -> None:
    assert experiment["tfidf"]["fit_size"] <= len(experiment["split"]["tune"]["submissions"])


def test_metrics_consistent(experiment: dict[str, Any]) -> None:
    for block in experiment["methods"].values():
        result = block["eval"]
        assert result["tp"] + result["fp"] + result["fn"] + result["tn"] == result["pairs"]
        assert result["pairs"] == experiment["split"]["eval"]["pairs"]
        for name, (low, high) in block["eval_ci95"].items():
            assert 0 <= low <= high <= 1, name


def test_errors_reference_eval_pairs(experiment: dict[str, Any]) -> None:
    eval_ids = set(experiment["split"]["eval"]["submissions"])
    kinds = {e["kind"] for e in experiment["errors"]}
    assert kinds <= {"false_positive", "false_negative", "uncertain"}
    assert all({e["left_id"], e["right_id"]} <= eval_ids for e in experiment["errors"])
    assert any(e["template_only"] for e in experiment["errors"])


def test_grouped_cv_does_not_mix_families(experiment: dict[str, Any]) -> None:
    folds = experiment["grouped_cv"]["per_fold"]
    families = [set(fold["test_families"]) for fold in folds]
    assert all(not a & b for i, a in enumerate(families) for b in families[i + 1 :])
    assert set().union(*families) == set(experiment["split"]["tune"]["families"]) | set(
        experiment["split"]["eval"]["families"]
    )
    assert all(fold["test_positives"] > 0 for fold in folds)


def test_mlflow_run_reproduces(experiment: dict[str, Any], tmp_path: Path) -> None:
    mlflow = pytest.importorskip("mlflow")
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    run_ids = log_to_mlflow(experiment, uri, artifact_location=(tmp_path / "artifacts").as_uri())
    client = mlflow.tracking.MlflowClient(uri)
    stored = {client.get_run(run_id).info.run_name: client.get_run(run_id).data for run_id in run_ids}
    assert set(stored) == {"token_jaccard", "tfidf_cosine", "logreg", "grouped-cv"}
    for name, block in experiment["methods"].items():
        assert stored[name].metrics["eval_f1"] == pytest.approx(block["eval"]["f1"])
        assert stored[name].params["threshold"] == str(block["threshold"])
        assert stored[name].params["corpus_version"] == experiment["corpus_version"]
    artifacts = {item.path for item in client.list_artifacts(run_ids[0])}
    assert {"split.json", "predictions.json", "errors.json"} <= artifacts
