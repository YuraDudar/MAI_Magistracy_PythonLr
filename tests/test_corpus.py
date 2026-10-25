"""Учебный корпус ЛР 2: объём, происхождение, разметка пар и отсутствие утечки семейств."""

import json
from pathlib import Path
from typing import Any

import pytest
from conftest import LAB2_DIR

from school_lab.corpus import (
    LabeledPair,
    Provenance,
    check_pairs,
    check_split,
    load_pairs,
    load_provenance,
)
from school_lab.errors import ConfigError
from school_lab.models import Submission
from school_lab.parsing import parse_submission


def split_submissions(split: str) -> list[Submission]:
    lines = (LAB2_DIR / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
    return [parse_submission(json.loads(line)) for line in lines]


@pytest.fixture
def provenance() -> Provenance:
    return load_provenance(LAB2_DIR / "provenance.json")


@pytest.fixture
def pairs() -> list[LabeledPair]:
    return load_pairs(LAB2_DIR / "pairs.jsonl")


def test_corpus_size_and_provenance(provenance: Provenance, pairs: list[LabeledPair]) -> None:
    submissions = split_submissions("tune") + split_submissions("eval")
    assert len(submissions) >= 30 and len(pairs) >= 40
    assert sum(p.template_only for p in pairs) >= 5
    assert {s.submission_id for s in submissions} == {r.submission_id for r in provenance.submissions}
    assert len({s.student_id for s in submissions}) >= 25
    assert len({s.assignment_id for s in submissions}) >= 2
    assert {"exact_copy", "reformatted", "renamed", "independent", "template_only", "resubmission"} <= {
        r.variant for r in provenance.submissions
    }


def test_split_files_match_families(provenance: Provenance) -> None:
    tune, evaluation = split_submissions("tune"), split_submissions("eval")
    assert check_split(provenance, "tune", tune) == len(tune)
    assert check_split(provenance, "eval", evaluation) == len(evaluation)
    tune_families = {provenance.record(s.submission_id).family_id for s in tune}
    eval_families = {provenance.record(s.submission_id).family_id for s in evaluation}
    assert not tune_families & eval_families
    assert tune_families == provenance.families_in("tune")


def test_both_splits_have_positive_and_template_pairs(
    provenance: Provenance, pairs: list[LabeledPair]
) -> None:
    check_pairs(provenance, pairs)
    for split in ("tune", "eval"):
        chosen = [p for p in pairs if provenance.split_of(p.left_id) == split]
        assert any(p.derivation_relation for p in chosen) and any(p.template_only for p in chosen)
        assert any(not p.derivation_relation for p in chosen)


def test_pairs_are_different_students_same_assignment(pairs: list[LabeledPair]) -> None:
    by_id = {s.submission_id: s for s in split_submissions("tune") + split_submissions("eval")}
    for pair in pairs:
        left, right = by_id[pair.left_id], by_id[pair.right_id]
        assert left.assignment_id == right.assignment_id and left.student_id != right.student_id


def test_leaked_submission_detected(provenance: Provenance) -> None:
    """Производная из оценочного семейства, попавшая в файл настройки, - утечка."""
    leaked = split_submissions("tune") + [split_submissions("eval")[0]]
    with pytest.raises(ConfigError, match="не из набора tune"):
        check_split(provenance, "tune", leaked)


def test_pair_across_splits_rejected(provenance: Provenance) -> None:
    pair = LabeledPair(left_id="sub-201", right_id="sub-401", derivation_relation=False, template_only=True)
    with pytest.raises(ConfigError, match="пересекает"):
        check_pairs(provenance, [pair])


def test_inconsistent_label_rejected(provenance: Provenance) -> None:
    pair = LabeledPair(left_id="sub-001", right_id="sub-004", derivation_relation=True, template_only=False)
    with pytest.raises(ConfigError, match="family_id"):
        check_pairs(provenance, [pair])


def test_unknown_family_rejected(tmp_path: Path) -> None:
    raw: dict[str, Any] = json.loads((LAB2_DIR / "provenance.json").read_text(encoding="utf-8"))
    raw["submissions"][0]["family_id"] = "nope"
    path = tmp_path / "provenance.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ConfigError, match="Неизвестные семейства"):
        load_provenance(path)


@pytest.mark.parametrize(
    "line",
    [
        '{"left_id": "a", "right_id": "a", "derivation_relation": false, "template_only": false}',
        '{"left_id": "a", "right_id": "b", "derivation_relation": true, "template_only": true}',
        '{"left_id": "a", "right_id": "b", "derivation_relation": "yes", "template_only": false}',
    ],
)
def test_bad_pair_line(tmp_path: Path, line: str) -> None:
    path = tmp_path / "pairs.jsonl"
    path.write_text(line + "\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_pairs(path)
