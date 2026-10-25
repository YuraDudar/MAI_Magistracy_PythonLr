"""Ленивый конвейер read -> validate -> features. В памяти одновременно одна запись источника;
ошибки записей складываются в переданный список, обработка продолжается."""

from collections.abc import Generator, Iterable, Mapping

from school_lab.config import SimilarityConfig
from school_lab.errors import SubmissionError
from school_lab.features import CodeFeatures, extract_features
from school_lab.hashing import submission_hash
from school_lab.models import Assignment, Submission
from school_lab.parsing import parse_submission
from school_lab.services import RecordError, record_error
from school_lab.sources import SubmissionSource


def read_submissions(
    source: SubmissionSource, errors: list[RecordError]
) -> Generator[tuple[int, Submission], None, None]:
    """Проверенные сдачи с номером строки. Повтор с тем же содержимым пропускается, с другим - conflict.
    Для этого хранятся только хеши уже встреченных сдач."""
    seen: dict[str, str] = {}
    with source.open() as records:
        for record in records:
            if record.error is not None:
                errors.append(record_error(record.line_no, record.error))
                continue
            try:
                submission = parse_submission(record.raw)
            except SubmissionError as exc:
                errors.append(record_error(record.line_no, exc))
                continue
            digest = submission_hash(submission)
            previous = seen.get(submission.submission_id)
            if previous is None:
                seen[submission.submission_id] = digest
                yield record.line_no, submission
            elif previous != digest:
                conflict = SubmissionError(
                    "conflict", "submission_id", "Для новой версии нужен новый submission_id"
                )
                errors.append(record_error(record.line_no, conflict))


def extract_all(
    items: Iterable[tuple[int, Submission]],
    assignments: Mapping[str, Assignment],
    config: SimilarityConfig,
    errors: list[RecordError],
) -> Generator[CodeFeatures, None, None]:
    """Признаки по шаблону своего задания. Сдача неизвестного задания - ошибка записи."""
    for line_no, submission in items:
        assignment = assignments.get(submission.assignment_id)
        if assignment is None:
            errors.append(
                {
                    "line_no": line_no,
                    "code": "unknown_assignment",
                    "field": "assignment_id",
                    "message": f"Задание {submission.assignment_id} не найдено",
                }
            )
            continue
        yield extract_features(submission, assignment.allowed_template, config)


def features_from(
    source: SubmissionSource,
    assignments: Mapping[str, Assignment],
    config: SimilarityConfig,
    errors: list[RecordError],
) -> Generator[CodeFeatures, None, None]:
    return extract_all(read_submissions(source, errors), assignments, config, errors)
