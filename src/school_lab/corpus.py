"""Учебный корпус ЛР 2: происхождение сдач, размеченные пары и разбиение по семействам.
Разметка хранится отдельно от сдач и не попадает в признаки. derivation_relation и template_only -
происхождение примера, а не вердикт о плагиате."""

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

from pydantic import Field, ValidationError, model_validator
from pydantic_core import PydanticCustomError

from school_lab.errors import ConfigError
from school_lab.models import DomainModel, NonEmptyStr, Submission

Split = Literal["tune", "eval"]


class FamilyRecord(DomainModel):
    """Семейство: исходное решение и все его производные. Целиком относится к одному набору."""

    family_id: NonEmptyStr
    split: Split
    description: NonEmptyStr


class ProvenanceRecord(DomainModel):
    submission_id: NonEmptyStr
    assignment_id: NonEmptyStr
    family_id: NonEmptyStr
    origin: Literal["lecture", "synthetic"]
    variant: NonEmptyStr


class Provenance(DomainModel):
    corpus_version: NonEmptyStr
    families: tuple[FamilyRecord, ...] = Field(strict=False)
    submissions: tuple[ProvenanceRecord, ...] = Field(strict=False)

    @model_validator(mode="after")
    def _references(self) -> "Provenance":
        family_ids = [item.family_id for item in self.families]
        submission_ids = [item.submission_id for item in self.submissions]
        if len(set(family_ids)) != len(family_ids) or len(set(submission_ids)) != len(submission_ids):
            raise PydanticCustomError("provenance", "family_id и submission_id должны быть уникальны")
        unknown = {item.family_id for item in self.submissions} - set(family_ids)
        if unknown:
            raise PydanticCustomError(
                "provenance", "Неизвестные семейства: {unknown}", {"unknown": sorted(unknown)}
            )
        return self

    def record(self, submission_id: str) -> ProvenanceRecord:
        for item in self.submissions:
            if item.submission_id == submission_id:
                return item
        raise ConfigError(f"Нет происхождения для {submission_id}")

    def split_of(self, submission_id: str) -> Split:
        family_id = self.record(submission_id).family_id
        return next(item.split for item in self.families if item.family_id == family_id)

    def families_in(self, split: Split) -> set[str]:
        return {item.family_id for item in self.families if item.split == split}


class LabeledPair(DomainModel):
    """Размеченная пара. derivation_relation: одна работа получена из другой;
    template_only: общее у пары объясняется только разрешённым шаблоном."""

    left_id: NonEmptyStr
    right_id: NonEmptyStr
    derivation_relation: bool
    template_only: bool

    @model_validator(mode="after")
    def _consistent(self) -> "LabeledPair":
        if self.left_id == self.right_id:
            raise PydanticCustomError("pair", "Пара из одной сдачи не размечается")
        if self.derivation_relation and self.template_only:
            raise PydanticCustomError("pair", "Производная пара не может быть только шаблоном")
        return self


def load_provenance(path: Path) -> Provenance:
    try:
        return Provenance.model_validate(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"Происхождение корпуса {path} не загружено: {exc}") from exc


def load_pairs(path: Path) -> list[LabeledPair]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ConfigError(f"Пары {path} не прочитаны: {exc}") from exc
    pairs = []
    for number, line in enumerate(lines, 1):
        try:
            pairs.append(LabeledPair.model_validate_json(line))
        except ValidationError as exc:
            raise ConfigError(f"{path}:{number}: {exc.errors()[0]['msg']}") from exc
    return pairs


def check_split(provenance: Provenance, split: Split, submissions: Iterable[Submission]) -> int:
    """Сдачи файла набора: происхождение известно, задание совпадает, семейство из этого набора."""
    count = 0
    for submission in submissions:
        record = provenance.record(submission.submission_id)
        if record.assignment_id != submission.assignment_id:
            raise ConfigError(f"{submission.submission_id}: задание не совпадает с происхождением")
        if provenance.split_of(submission.submission_id) != split:
            raise ConfigError(
                f"{submission.submission_id}: семейство {record.family_id} не из набора {split}"
            )
        count += 1
    return count


def check_pairs(provenance: Provenance, pairs: Iterable[LabeledPair]) -> None:
    """Пара не пересекает разбиение, разметка согласована с семействами."""
    for pair in pairs:
        left, right = provenance.record(pair.left_id), provenance.record(pair.right_id)
        name = f"{pair.left_id}/{pair.right_id}"
        if left.assignment_id != right.assignment_id:
            raise ConfigError(f"{name}: пара из разных заданий")
        if provenance.split_of(pair.left_id) != provenance.split_of(pair.right_id):
            raise ConfigError(f"{name}: пара пересекает настройку и оценку")
        if pair.derivation_relation != (left.family_id == right.family_id):
            raise ConfigError(f"{name}: derivation_relation не согласован с family_id")
