"""Сравнение пар и top-k: точная копия, шаблон, пустые признаки, некорректный код, self-match,
повторная версия студента, evidence и отделение fit TF-IDF от оценочных данных."""

import json
from typing import Any

import pytest
from conftest import LAB2_DIR, lab2_features, make_submission
from sklearn.metrics.pairwise import cosine_similarity

from school_lab.config import SimilarityConfig
from school_lab.errors import AnalysisFailure, ConfigError
from school_lab.features import extract_features
from school_lab.models import Assignment
from school_lab.similarity import PairResult, SimilarityService, TfidfCosine, TokenJaccard, merge_spans


def labeled_pairs() -> list[dict[str, Any]]:
    return [json.loads(line) for line in (LAB2_DIR / "pairs.jsonl").read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize("pair", [("sub-001", "sub-002"), ("sub-301", "sub-302")], ids=["lecture", "eval"])
def test_exact_copy_gets_max_score(any_service: SimilarityService, pair: tuple[str, str]) -> None:
    result = any_service.compare(*pair)
    assert result.status == "scored" and result.score == pytest.approx(1.0)
    assert result.review_required and result.evidence


@pytest.mark.parametrize("pair", [("sub-001", "sub-003"), ("sub-001", "sub-007"), ("sub-201", "sub-202")])
def test_renamed_and_reformatted_copies(any_service: SimilarityService, pair: tuple[str, str]) -> None:
    assert any_service.compare(*pair).score == pytest.approx(1.0)


def test_independent_solutions_score_lower(any_service: SimilarityService) -> None:
    copy = any_service.compare("sub-001", "sub-002").score
    for other in ("sub-004", "sub-006", "sub-013"):
        independent = any_service.compare("sub-001", other).score
        assert independent is not None and copy is not None and independent < copy


def test_template_overlap_is_explained_not_accused(any_service: SimilarityService) -> None:
    """У sub-004 и sub-006 общий только шаблон: он исключён из score и показан отдельно."""
    result = any_service.compare("sub-004", "sub-006")
    assert not result.review_required
    assert {e.submission_id for e in result.template_evidence} == {"sub-004", "sub-006"}
    assert "шаблона" in result.explanation
    template_lines = {(e.submission_id, e.start_line) for e in result.template_evidence}
    assert not template_lines & {(e.submission_id, e.start_line) for e in result.evidence}


def test_template_only_pair_has_no_score(any_service: SimilarityService) -> None:
    """sub-309 - только шаблон и pass: сравнивать нечего, сигнала нет."""
    result = any_service.compare("sub-309", "sub-301")
    assert result.status == "insufficient_data" and result.score is None and not result.review_required
    assert result.template_evidence and result.evidence == ()


def test_empty_features(any_service: SimilarityService) -> None:
    result = any_service.compare("sub-009", "sub-001")
    assert result.status == "insufficient_data" and result.score is None
    assert "Недостаточно данных" in result.explanation


def test_jaccard_empty_union_is_none(
    raw_submission: dict[str, Any], similarity_config: SimilarityConfig
) -> None:
    empty = extract_features(make_submission(raw_submission, code="# нет кода\n"), None, similarity_config)
    assert TokenJaccard().score(empty, empty) is None


def test_invalid_code(any_service: SimilarityService) -> None:
    result = any_service.compare("sub-310", "sub-301")
    assert result.status == "invalid_code" and result.score is None and not result.review_required
    assert "не токенизируется" in result.explanation


def test_syntax_error_compared_by_tokens_with_note(any_service: SimilarityService) -> None:
    result = any_service.compare("sub-008", "sub-010")
    assert result.status == "scored"
    assert "sub-008: SyntaxError" in result.explanation and "по токенам" in result.explanation


def test_self_match_rejected(any_service: SimilarityService) -> None:
    with pytest.raises(AnalysisFailure) as error:
        any_service.compare("sub-001", "sub-001")
    assert error.value.code == "self_match"


def test_other_assignment_rejected(any_service: SimilarityService) -> None:
    with pytest.raises(AnalysisFailure) as error:
        any_service.compare("sub-001", "sub-201")
    assert error.value.code == "assignment_mismatch"


def test_same_student_versions_not_flagged(any_service: SimilarityService) -> None:
    result = any_service.compare("sub-001", "sub-012")
    assert result.same_student and result.score == pytest.approx(1.0) and not result.review_required


@pytest.mark.parametrize("query", ["sub-001", "sub-012", "sub-301", "sub-305", "sub-401"])
def test_top_k_contract(any_service: SimilarityService, query: str) -> None:
    result = any_service.top_k(query, k=3)
    query_features = any_service.get(query)
    assert len(result.candidates) <= 3
    for item in result.candidates:
        assert item.left_id == query and item.right_id != query
        assert item.assignment_id == query_features.assignment_id and not item.same_student
    scores = [item.score for item in result.candidates]
    assert scores == sorted(scores, reverse=True)  # type: ignore[type-var]
    all_ids = [c.right_id for c in result.candidates + result.own_versions] + list(result.unscored)
    assert query not in all_ids
    assert result.compared == len(any_service.ids(query_features.assignment_id)) - 1


def test_top_k_separates_own_versions(token_service: SimilarityService) -> None:
    result = token_service.top_k("sub-001", k=20)
    assert [r.right_id for r in result.own_versions] == ["sub-012"]
    assert "sub-012" not in [r.right_id for r in result.candidates]
    assert set(result.unscored) == {"sub-009"}  # только комментарий


def test_top_k_rejects_bad_k(token_service: SimilarityService) -> None:
    with pytest.raises(AnalysisFailure):
        token_service.top_k("sub-001", k=0)


def test_evidence_points_to_existing_lines(any_service: SimilarityService) -> None:
    sources = {
        json.loads(line)["submission_id"]: json.loads(line)["code"]
        for split in ("tune", "eval")
        for line in (LAB2_DIR / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
    }
    for pair in labeled_pairs():
        result = any_service.compare(pair["left_id"], pair["right_id"])
        for evidence in result.evidence + result.template_evidence:
            lines = sources[evidence.submission_id].splitlines()
            assert evidence.end_line <= len(lines)
            assert lines[evidence.start_line - 1].strip() and lines[evidence.end_line - 1].strip()


def test_score_symmetric_and_bounded(any_service: SimilarityService) -> None:
    for pair in labeled_pairs():
        forward = any_service.compare(pair["left_id"], pair["right_id"])
        backward = any_service.compare(pair["right_id"], pair["left_id"])
        assert forward.status == backward.status
        if forward.score is not None:
            assert backward.score == pytest.approx(forward.score) and 0 <= forward.score <= 1


def test_threshold_controls_signal_and_hash(
    similarity_config: SimilarityConfig, assignment_map: dict[str, Assignment]
) -> None:
    def with_threshold(value: float) -> SimilarityConfig:
        thresholds = similarity_config.thresholds.model_copy(update={"token_jaccard": value})
        return similarity_config.model_copy(update={"thresholds": thresholds})

    features = lab2_features("tune")
    services = [SimilarityService(TokenJaccard(), with_threshold(t), assignment_map) for t in (0.5, 0.99)]
    for service in services:
        service.add_all(features)
    loose, tight = (service.compare("sub-001", "sub-005") for service in services)
    assert loose.score == tight.score and loose.review_required and not tight.review_required
    assert loose.config_hash != tight.config_hash


def test_config_hash_tracks_template(
    similarity_config: SimilarityConfig, assignment_map: dict[str, Assignment]
) -> None:
    changed = dict(assignment_map)
    changed["assignment-01"] = assignment_map["assignment-01"].model_copy(
        update={"allowed_template": "x = 1\n"}
    )
    before = SimilarityService(TokenJaccard(), similarity_config, assignment_map)
    after = SimilarityService(TokenJaccard(), similarity_config, changed)
    assert before.config_hash("assignment-01") != after.config_hash("assignment-01")
    assert before.config_hash("assignment-03") == after.config_hash("assignment-03")


def test_tfidf_fit_only_on_tune(similarity_config: SimilarityConfig) -> None:
    tune, evaluation = lab2_features("tune"), lab2_features("eval")
    method = TfidfCosine(tune)
    vocabulary = method.vocabulary_size
    fingerprint = method.fingerprint
    for left, right in zip(evaluation, evaluation[1:], strict=False):
        method.score(left, right)
    assert method.vocabulary_size == vocabulary == len(method._vectorizer.vocabulary_)
    assert method.fingerprint == fingerprint
    assert TfidfCosine(tune + evaluation).fingerprint != fingerprint


def test_tfidf_score_matches_sklearn_cosine() -> None:
    """Оптимизированный косинус совпадает с эталонным расчётом sklearn: смысл score не изменился."""
    tune, evaluation = lab2_features("tune"), lab2_features("eval")
    method = TfidfCosine(tune)
    by_id = {f.submission_id: f for f in tune + evaluation}
    for pair in labeled_pairs():
        left, right = by_id[pair["left_id"]], by_id[pair["right_id"]]
        matrix = method._vectorizer.transform([left, right])
        expected = cosine_similarity(matrix[0], matrix[1])[0, 0]
        score = method.score(left, right)
        if matrix[0].nnz and matrix[1].nnz:
            assert score == pytest.approx(expected, abs=1e-12)
        else:
            assert score is None


def test_tfidf_unknown_ngrams_are_insufficient(
    raw_submission: dict[str, Any], similarity_config: SimilarityConfig, assignment_map: dict[str, Assignment]
) -> None:
    service = SimilarityService(TfidfCosine(lab2_features("tune")), similarity_config, assignment_map)
    for sid, code in (
        ("x-1", "while True:\n    yield await zz\n"),
        ("x-2", "while True:\n    yield await zz\n"),
    ):
        submission = make_submission(raw_submission, submission_id=sid, student_id=sid, code=code)
        service.add(extract_features(submission, None, similarity_config))
    result = service.compare("x-1", "x-2")
    assert result.status == "insufficient_data" and result.score is None
    assert TokenJaccard().score(service.get("x-1"), service.get("x-2")) == 1.0


def test_tfidf_needs_nonempty_fit(
    raw_submission: dict[str, Any], similarity_config: SimilarityConfig
) -> None:
    empty = extract_features(make_submission(raw_submission, code="# пусто\n"), None, similarity_config)
    with pytest.raises(ConfigError):
        TfidfCosine([empty])


def test_duplicate_index_entry(token_service: SimilarityService) -> None:
    with pytest.raises(AnalysisFailure):
        token_service.add(token_service.get("sub-001"))


def test_pair_result_invariants(token_service: SimilarityService) -> None:
    valid = token_service.compare("sub-001", "sub-002").model_dump()
    with pytest.raises(ValueError):
        PairResult.model_validate({**valid, "score": None})
    with pytest.raises(ValueError):
        PairResult.model_validate({**valid, "same_student": True})


def test_merge_spans() -> None:
    assert merge_spans([(5, 5), (1, 2), (3, 3), (7, 9), (8, 8)]) == [(1, 3), (5, 5), (7, 9)]
