"""Решения преподавателя и открытая студенту обратная связь."""

from typing import Literal, Self
from uuid import uuid4

from pydantic import Field, model_validator

from school_lab.jobs import now
from school_lab.models import AwareTimestamp, DomainModel, NonEmptyStr


class DecisionInput(DomainModel):
    outcome: Literal["no_issue", "needs_clarification", "policy_violation"]
    rationale: str = ""
    feedback: str = ""

    @model_validator(mode="after")
    def check_reason(self) -> Self:
        if self.outcome == "policy_violation" and not self.rationale.strip():
            raise ValueError("Для нарушения требуется обоснование")
        return self


class TeacherDecision(DecisionInput):
    decision_id: str = Field(default_factory=lambda: uuid4().hex)
    report_id: NonEmptyStr
    teacher_id: NonEmptyStr
    created_at: AwareTimestamp = Field(default_factory=now)
