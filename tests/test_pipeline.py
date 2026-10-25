"""Ленивый конвейер read -> validate -> features: ошибки записей, повторы, освобождение файла."""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from conftest import DATA_DIR

from school_lab.config import SimilarityConfig
from school_lab.models import Assignment
from school_lab.pipeline import features_from, read_submissions
from school_lab.services import RecordError
from school_lab.sources import InMemorySource, JSONLSource, SourceRecord


class CountingSource:
    """Источник, который считает выданные записи: проверка ленивости."""

    def __init__(self, values: list[dict[str, Any]]) -> None:
        self.values = values
        self.pulled = 0

    @contextmanager
    def open(self) -> Iterator[Iterator[SourceRecord]]:
        def records() -> Iterator[SourceRecord]:
            for number, raw in enumerate(self.values, 1):
                self.pulled += 1
                yield SourceRecord(number, raw)

        yield records()


def test_pipeline_is_lazy(
    public_submissions: list[dict[str, Any]],
    assignment_map: dict[str, Assignment],
    similarity_config: SimilarityConfig,
) -> None:
    source = CountingSource(public_submissions)
    errors: list[RecordError] = []
    stream = features_from(source, assignment_map, similarity_config, errors)
    assert source.pulled == 0
    first = next(stream)
    assert first.submission_id == "sub-001" and source.pulled == 1
    stream.close()


def test_record_errors_do_not_stop_stream(
    assignment_map: dict[str, Assignment], similarity_config: SimilarityConfig
) -> None:
    errors: list[RecordError] = []
    source = JSONLSource(DATA_DIR / "invalid_submissions.jsonl")
    result = list(features_from(source, assignment_map, similarity_config, errors))
    assert [f.submission_id for f in result] == ["sub-001", "sub-002"]
    assert len(errors) == 17 and all(e["line_no"] > 2 for e in errors)
    assert source.last_closed is True


def test_duplicate_skipped_conflict_reported(raw_submission: dict[str, Any]) -> None:
    changed = {**raw_submission, "code": "print(1)\n"}
    errors: list[RecordError] = []
    items = list(read_submissions(InMemorySource([raw_submission, raw_submission, changed]), errors))
    assert [line for line, _ in items] == [1]
    assert [(e["line_no"], e["code"]) for e in errors] == [(3, "conflict")]


def test_unknown_assignment(
    raw_submission: dict[str, Any], assignment_map: dict[str, Assignment], similarity_config: SimilarityConfig
) -> None:
    errors: list[RecordError] = []
    other = {**raw_submission, "assignment_id": "assignment-99"}
    assert list(features_from(InMemorySource([other]), assignment_map, similarity_config, errors)) == []
    assert errors[0]["code"] == "unknown_assignment" and errors[0]["line_no"] == 1


def test_file_closed_after_early_stop(
    tmp_path: Path,
    public_submissions: list[dict[str, Any]],
    assignment_map: dict[str, Assignment],
    similarity_config: SimilarityConfig,
) -> None:
    path = tmp_path / "s.jsonl"
    path.write_text("".join(json.dumps(v) + "\n" for v in public_submissions), encoding="utf-8")
    source = JSONLSource(path)
    stream = features_from(source, assignment_map, similarity_config, [])
    next(stream)
    stream.close()
    assert source.last_closed is True
