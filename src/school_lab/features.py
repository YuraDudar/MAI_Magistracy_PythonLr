"""Признаки кода для сравнения: токены через tokenize, n-граммы и строки шаблона отдельно.
Исходный код не меняется; номера строк относятся к исходному полю code."""

import ast
import builtins
import io
import keyword
import tokenize
from dataclasses import dataclass

from school_lab.config import SimilarityConfig
from school_lab.hashing import submission_hash
from school_lab.models import Submission

# Служебные токены не несут смысла решения: разметка строк, отступы, комментарии.
SKIPPED = frozenset(
    {
        tokenize.COMMENT,
        tokenize.NL,
        tokenize.NEWLINE,
        tokenize.INDENT,
        tokenize.DEDENT,
        tokenize.ENCODING,
        tokenize.ENDMARKER,
        tokenize.TYPE_COMMENT,
    }
)
STRING_PARTS = frozenset({tokenize.STRING, tokenize.FSTRING_MIDDLE})
KEPT_NAMES = frozenset(keyword.kwlist) | frozenset(dir(builtins))

Span = tuple[int, int]


@dataclass(frozen=True, slots=True)
class CodeFeatures:
    """Признаки одной сдачи. ngrams: n-грамма -> диапазоны строк всех её вхождений."""

    submission_id: str
    student_id: str
    assignment_id: str
    submission_hash: str
    line_count: int
    ngrams: dict[str, tuple[Span, ...]]
    template_lines: tuple[int, ...]
    token_count: int
    syntax_error: str | None = None
    error: str | None = None

    @property
    def is_empty(self) -> bool:
        return not self.ngrams


def template_line_numbers(code: str, template: str | None) -> tuple[int, ...]:
    """Запасной вариант для кода, который не токенизируется: сравнение строк без краевых пробелов."""
    allowed = {line.strip() for line in (template or "").splitlines() if line.strip()}
    return tuple(n for n, line in enumerate(code.splitlines(), 1) if line.strip() in allowed)


def _normalize(token: tokenize.TokenInfo, normalize_names: bool) -> str:
    if token.type in STRING_PARTS:
        return "STR"
    if normalize_names and token.type == tokenize.NAME and token.string not in KEPT_NAMES:
        return "ID"
    return token.string


Token = tuple[str, int, int]  # нормализованный текст, первая и последняя строка


def _tokens(code: str, normalize_names: bool) -> list[Token]:
    """Значимые токены. Имена в строках import не нормализуются: это API, а не переменные."""
    result: list[Token] = []
    line_start, in_import = True, False
    for token in tokenize.generate_tokens(io.StringIO(code).readline):
        if token.type == tokenize.NEWLINE:
            line_start, in_import = True, False
        if token.type in SKIPPED:
            continue
        if line_start:
            in_import = token.string in ("import", "from")
            line_start = False
        result.append((_normalize(token, normalize_names and not in_import), token.start[0], token.end[0]))
    return result


def _line_signatures(tokens: list[Token]) -> dict[int, tuple[str, ...]]:
    lines: dict[int, list[str]] = {}
    for text, line, _ in tokens:
        lines.setdefault(line, []).append(text)
    return {line: tuple(texts) for line, texts in lines.items()}


def _template_signatures(template: str | None, normalize_names: bool) -> set[tuple[str, ...]]:
    """Строки шаблона в той же нормализации, что и код: переименование параметра не мешает."""
    try:
        return set(_line_signatures(_tokens(template or "", normalize_names)).values())
    except (tokenize.TokenError, SyntaxError):
        return set()


def _syntax_error(code: str) -> str | None:
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return f"SyntaxError, строка {exc.lineno}: {exc.msg}"
    return None


def extract_features(submission: Submission, template: str | None, config: SimilarityConfig) -> CodeFeatures:
    """Токены вне строк шаблона -> n-граммы. Ошибка tokenize даёт пустые признаки с причиной."""
    code = submission.code

    def make(
        ngrams: dict[str, tuple[Span, ...]],
        template_lines: tuple[int, ...],
        token_count: int,
        **notes: str | None,
    ) -> CodeFeatures:
        return CodeFeatures(
            submission_id=submission.submission_id,
            student_id=submission.student_id,
            assignment_id=submission.assignment_id,
            submission_hash=submission_hash(submission),
            line_count=len(code.splitlines()),
            ngrams=ngrams,
            template_lines=template_lines,
            token_count=token_count,
            syntax_error=notes.get("syntax_error"),
            error=notes.get("error"),
        )

    try:
        all_tokens = _tokens(code, config.normalize_names)
    except (tokenize.TokenError, SyntaxError) as exc:
        message = exc.args[0] if exc.args else type(exc).__name__
        return make({}, template_line_numbers(code, template), 0, error=f"Код не токенизируется: {message}")

    allowed = _template_signatures(template, config.normalize_names)
    template_lines = tuple(
        line for line, signature in _line_signatures(all_tokens).items() if signature in allowed
    )
    skip = set(template_lines)
    tokens = [token for token in all_tokens if token[1] not in skip]
    size = config.ngram_size
    ngrams: dict[str, list[Span]] = {}
    for index in range(len(tokens) - size + 1):
        window = tokens[index : index + size]
        key = " ".join(text for text, _, _ in window)
        ngrams.setdefault(key, []).append((window[0][1], window[-1][2]))
    return make(
        {key: tuple(spans) for key, spans in ngrams.items()},
        template_lines,
        len(tokens),
        syntax_error=_syntax_error(code),
    )
