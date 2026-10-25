"""Признаки кода: tokenize без комментариев и служебных токенов, шаблон отдельно, ошибки кода."""

from typing import Any

import pytest
from conftest import make_submission

from school_lab.config import SimilarityConfig
from school_lab.features import extract_features
from school_lab.models import Assignment

TEMPLATE = "from typing import Iterable\n\ndef solve(values: Iterable[int]) -> int:\n"
BODY = "    return sum(x * x for x in values if x >= 0)\n"


def features(
    raw: dict[str, Any], config: SimilarityConfig, code: str, template: str | None = TEMPLATE
) -> Any:
    return extract_features(make_submission(raw, code=code), template, config)


def test_formatting_and_comments_ignored(
    raw_submission: dict[str, Any], similarity_config: SimilarityConfig
) -> None:
    plain = features(raw_submission, similarity_config, TEMPLATE + BODY)
    noisy = features(
        raw_submission,
        similarity_config,
        "from typing import Iterable\n# комментарий\n\n\ndef solve(values: Iterable[int]) -> int:\n"
        "    # ещё один\n    return sum( x*x for x in values if x>=0 )  # хвост\n",
    )
    assert plain.ngrams.keys() == noisy.ngrams.keys()
    assert all(" # " not in key and "комментарий" not in key for key in noisy.ngrams)


def test_renaming_normalized_only_when_enabled(
    raw_submission: dict[str, Any], similarity_config: SimilarityConfig
) -> None:
    renamed_body = "    return sum(item * item for item in values if item >= 0)\n"
    for normalize, same in ((True, True), (False, False)):
        config = similarity_config.model_copy(update={"normalize_names": normalize})
        original = features(raw_submission, config, TEMPLATE + BODY)
        renamed = features(raw_submission, config, TEMPLATE + renamed_body)
        assert (original.ngrams.keys() == renamed.ngrams.keys()) is same


def test_builtins_keywords_and_imports_kept(
    raw_submission: dict[str, Any], similarity_config: SimilarityConfig
) -> None:
    result = features(
        raw_submission, similarity_config, "from functools import reduce\n" + BODY, template=None
    )
    assert "from functools import" in result.ngrams
    assert "return sum (" in result.ngrams
    assert "ID * ID" in result.ngrams


def test_strings_normalized(raw_submission: dict[str, Any], similarity_config: SimilarityConfig) -> None:
    result = features(raw_submission, similarity_config, 'print("привет", f"{x} мир")\n', template=None)
    assert any("STR" in key for key in result.ngrams)
    assert not any("привет" in key or "мир" in key for key in result.ngrams)


def test_template_lines_excluded_and_kept_apart(
    raw_submission: dict[str, Any], similarity_config: SimilarityConfig
) -> None:
    result = features(raw_submission, similarity_config, TEMPLATE + BODY)
    assert result.template_lines == (1, 3)
    assert not any("import" in key or "def" in key for key in result.ngrams)
    assert {span[0] for spans in result.ngrams.values() for span in spans} == {4}


def test_template_found_after_renamed_parameter(
    raw_submission: dict[str, Any], similarity_config: SimilarityConfig
) -> None:
    code = "from typing import Iterable\n\ndef solve(items: Iterable[int]) -> int:\n" + BODY.replace(
        "values", "items"
    )
    assert features(raw_submission, similarity_config, code).template_lines == (1, 3)


def test_import_of_other_module_is_not_template(
    raw_submission: dict[str, Any], similarity_config: SimilarityConfig
) -> None:
    code = "from functools import reduce\n" + TEMPLATE + BODY
    assert features(raw_submission, similarity_config, code).template_lines == (2, 4)


def test_spans_point_to_existing_lines(
    raw_submission: dict[str, Any], similarity_config: SimilarityConfig
) -> None:
    code = TEMPLATE + "    total = 0\n\n    for x in values:\n        total += x\n    return total\n"
    result = features(raw_submission, similarity_config, code)
    lines = code.splitlines()
    for spans in result.ngrams.values():
        for start, end in spans:
            assert 1 <= start <= end <= result.line_count
            assert lines[start - 1].strip() and lines[end - 1].strip()


@pytest.mark.parametrize(
    "code",
    ["# только комментарий\n", "", "x\n", TEMPLATE, TEMPLATE + "    pass\n"],
    ids=["comment", "empty", "short", "template", "template-pass"],
)
def test_empty_features(
    raw_submission: dict[str, Any], similarity_config: SimilarityConfig, code: str
) -> None:
    result = features(raw_submission, similarity_config, code)
    assert result.is_empty and result.error is None


def test_syntax_error_keeps_tokens(
    raw_submission: dict[str, Any], similarity_config: SimilarityConfig
) -> None:
    result = features(
        raw_submission, similarity_config, "def solve(values)\n    return sum(values)\n", template=None
    )
    assert result.syntax_error is not None and "строка 1" in result.syntax_error
    assert not result.is_empty and result.error is None


def test_tokenize_error_gives_explained_empty_features(
    raw_submission: dict[str, Any], similarity_config: SimilarityConfig
) -> None:
    result = features(raw_submission, similarity_config, TEMPLATE + "    return round(sum(values)\n")
    assert result.is_empty and result.error is not None
    assert result.template_lines == (1, 3)


def test_features_do_not_depend_on_declaration(
    raw_submission: dict[str, Any], similarity_config: SimilarityConfig, assignments: list[Assignment]
) -> None:
    declared = make_submission(
        raw_submission,
        ai_declaration={"used": True, "tool": "t", "purpose": "p", "verified_by_student": True},
    )
    plain = make_submission(raw_submission)
    template = assignments[0].allowed_template
    assert extract_features(declared, template, similarity_config).ngrams == (
        extract_features(plain, template, similarity_config).ngrams
    )
